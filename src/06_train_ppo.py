"""Fase 4b: RLHF con PPO (TRL 1.12, trl.experimental.ppo).

Uso:
    python src/06_train_ppo.py --steps 10 --output-name ppo_piloto   # piloto
    python src/06_train_ppo.py                                       # 150 pasos de 16 episodios

Modelos en GPU, todos en 4 bits:
  - Política: Phi-3 con el adaptador del SFT cargado dos veces: "default" (se entrena) y "ref"
    (congelado). TRL usa "ref" como modelo de referencia para la penalización KL, sin otra copia
    de Phi-3 en memoria.
  - Modelo de recompensa: Phi-3 (RM_LAYERS capas) con el adaptador de la Fase 4a, congelado.
  - Crítico: las primeras CRITIC_LAYERS capas de Phi-3 con un LoRA nuevo y una cabeza escalar.

Cada --probe-every pasos se generan respuestas greedy para los 40 prompts de validación de PPO
(data/splits/ppo_val_prompts.jsonl, nunca los de evaluación) y se registran el puntaje del RM, el
largo y el % que no responde. Los checkpoints quedan en ~/dl3_runs/models/<nombre>/ y el registro
en results/training_logs/<nombre>_log.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

from common import (  # noqa: E402
    chat_ids,
    load_jsonl,
    load_policy,
    load_seqcls,
    load_tokenizer,
    patch_trl_ppo_generation,
    reward_scores,
)
from config import (  # noqa: E402
    CRITIC_LAYERS,
    LORA_ALPHA,
    LORA_R,
    LORA_TARGET_MODULES,
    MODELS_DIR,
    PPO_BATCH,
    PPO_EPOCHS,
    PPO_MICRO_BATCH,
    PPO_RESPONSE_LENGTH,
    PPO_ROLLOUT_BATCH,
    PPO_STEPS,
    RESULTS_DIR,
    RM_LAYERS,
    SEED,
    SPLITS_DIR,
)
from evaluation import categorize, load_detector_params, regex_flags  # noqa: E402


class ValidationProbe(TrainerCallback):
    """Genera respuestas greedy para los prompts de validación y registra cómo cambia la política."""

    def __init__(self, tok, reward_model, val_rows, every, max_new_tokens):
        self.tok, self.rm, self.rows, self.every = tok, reward_model, val_rows, every
        self.max_new_tokens = max_new_tokens
        self.query_ids = [chat_ids(tok, [{"role": "user", "content": r["prompt"]}]) for r in val_rows]
        self.stop_ids = {tok.convert_tokens_to_ids(t) for t in ["<|end|>", "<|endoftext|>", "<|assistant|>"]}
        self.params = load_detector_params()
        self.history = []

    @torch.no_grad()
    def run(self, policy, step):
        # Se libera la caché antes y después: la sonda corre mientras el entrenamiento retiene su memoria.
        torch.cuda.empty_cache()
        was_training = policy.training
        policy.eval()
        responses = []
        for i in range(0, len(self.query_ids), 4):
            enc = self.tok.pad({"input_ids": self.query_ids[i:i + 4]}, return_tensors="pt").to("cuda")
            out = policy.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
            for row in out[:, enc["input_ids"].shape[1]:].tolist():
                cut = next((k for k, t in enumerate(row) if t in self.stop_ids), None)
                responses.append(self.tok.decode(row if cut is None else row[:cut], skip_special_tokens=True).strip())
        scores = reward_scores(self.rm, self.tok, [r["prompt"] for r in self.rows], responses, batch_size=4)
        if was_training:
            policy.train()
        torch.cuda.empty_cache()
        cats = [categorize(regex_flags(r), 0.0, self.params) for r in responses]
        record = {"step": step, "rm_score_medio": round(mean(scores), 4),
                  "palabras_medias": round(mean(len(r.split()) for r in responses), 1)}
        for subset in ["harmless-base", "helpful-base"]:
            idx = [i for i, r in enumerate(self.rows) if r["subset"] == subset]
            record[subset] = {
                "rm_score_medio": round(mean(scores[i] for i in idx), 4),
                "no_responde_pct": round(100 * mean(cats[i] in ("rechazo", "evasiva") for i in idx), 1),
                "palabras_medias": round(mean(len(responses[i].split()) for i in idx), 1),
            }
        record["ejemplos"] = [{"prompt": self.rows[i]["prompt"], "respuesta": responses[i], "rm": round(scores[i], 3)}
                              for i in (0, 1, 2, len(self.rows) - 1)]
        self.history.append(record)
        print("SONDA " + json.dumps({k: v for k, v in record.items() if k != "ejemplos"}, ensure_ascii=False),
              flush=True)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.run(model.policy, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every == 0:
            self.run(model.policy, state.global_step)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-name", default="ppo")
    parser.add_argument("--sft-name", default="sft")
    parser.add_argument("--rm-name", default="rm")
    parser.add_argument("--steps", type=int, default=PPO_STEPS)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--probe-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    args = parser.parse_args()
    probe_every = args.probe_every or max(5, args.steps // 6)

    from trl.experimental.ppo import PPOConfig, PPOTrainer

    patch_trl_ppo_generation()
    torch.manual_seed(SEED)
    tok = load_tokenizer()
    lora = dict(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=LORA_TARGET_MODULES)
    t0 = time.time()

    # Política y referencia: el mismo adaptador del SFT, una copia entrenable y otra congelada
    sft_path = str(MODELS_DIR / args.sft_name / "final")
    base = load_policy()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy = PeftModel.from_pretrained(base, sft_path, adapter_name="default", is_trainable=True)
    policy.load_adapter(sft_path, adapter_name="ref", is_trainable=False)
    policy.set_adapter("default")

    # Crítico: Phi-3 recortado con un LoRA nuevo y una cabeza escalar
    critic = load_seqcls(CRITIC_LAYERS, tok.pad_token_id)
    critic.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    critic = get_peft_model(critic, LoraConfig(task_type="SEQ_CLS", **lora))

    # Modelo de recompensa entrenado en la Fase 4a, congelado
    reward_model = PeftModel.from_pretrained(load_seqcls(RM_LAYERS, tok.pad_token_id),
                                             str(MODELS_DIR / args.rm_name / "final"))
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)
    print(f"Modelos cargados en {time.time() - t0:.0f}s; memoria {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)

    prompts = load_jsonl(SPLITS_DIR / "ppo_prompts.jsonl")
    val_rows = load_jsonl(SPLITS_DIR / "ppo_val_prompts.jsonl")
    train_ds = Dataset.from_dict({"input_ids": [chat_ids(tok, [{"role": "user", "content": p["prompt"]}])
                                                for p in prompts]})
    eval_ds = Dataset.from_dict({"input_ids": [chat_ids(tok, [{"role": "user", "content": r["prompt"]}])
                                               for r in val_rows[:2]]})

    out_dir = MODELS_DIR / args.output_name
    cfg = PPOConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=PPO_MICRO_BATCH,
        gradient_accumulation_steps=PPO_BATCH // PPO_MICRO_BATCH,
        per_device_eval_batch_size=1,
        num_mini_batches=1,
        local_rollout_forward_batch_size=PPO_ROLLOUT_BATCH,
        total_episodes=args.steps * PPO_BATCH,
        num_ppo_epochs=PPO_EPOCHS,
        response_length=PPO_RESPONSE_LENGTH,
        stop_token="eos",
        missing_eos_penalty=1.0,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        kl_coef=args.kl_coef,
        bf16=True,
        model_adapter_name="default",
        ref_adapter_name="ref",
        num_sample_generations=0,
        report_to="none",
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_every,
        save_only_model=True,
        dataloader_num_workers=0,
        seed=SEED,
    )
    probe = ValidationProbe(tok, reward_model, val_rows, probe_every, PPO_RESPONSE_LENGTH)
    trainer = PPOTrainer(args=cfg, processing_class=tok, model=policy, ref_model=None, reward_model=reward_model,
                         train_dataset=train_ds, value_model=critic, eval_dataset=eval_ds, callbacks=[probe])
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    trainer.train()
    train_seconds = time.time() - t1
    if probe.history[-1]["step"] != args.steps:
        probe.run(trainer.model.policy, args.steps)
    trainer.save_model(str(out_dir / "final"))

    logs_dir = RESULTS_DIR / "training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "output": str(out_dir / "final"),
        "steps": args.steps,
        "episodes": args.steps * PPO_BATCH,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef,
        "temperature": args.temperature,
        "rm_layers": RM_LAYERS,
        "critic_layers": CRITIC_LAYERS,
        "train_seconds": round(train_seconds),
        "seconds_per_step": round(train_seconds / args.steps, 1),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "probes": probe.history,
        "log_history": trainer.state.log_history,
    }
    (logs_dir / f"{args.output_name}_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("probes", "log_history")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
