"""Fase 0: prueba de humo del entorno.

Uso (desde la carpeta del proyecto, con el entorno virtual):
    python src/00_smoke_test.py env
    python src/00_smoke_test.py generate
    python src/00_smoke_test.py train
    python src/00_smoke_test.py ppo --rm-layers 32 --critic-layers 8

Cada comando agrega una línea JSON con sus mediciones en results/fase0/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from config import LORA_ALPHA, LORA_R, LORA_TARGET_MODULES, RESULTS_DIR, RUNS_DIR, SEED  # noqa: E402

OUT_DIR = RESULTS_DIR / "fase0"
GiB = 1024**3


def save(filename, data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def gib(x):
    return round(x / GiB, 2)


# ---------------------------------------------------------------------------
# env: versiones, GPU y una capa de 4 bits de bitsandbytes
# ---------------------------------------------------------------------------
def cmd_env(args):
    import importlib.metadata as md

    import bitsandbytes as bnb

    pkgs = ["torch", "transformers", "trl", "peft", "accelerate", "datasets", "bitsandbytes",
            "huggingface_hub", "tokenizers", "ollama"]
    info = {"python": sys.version.split()[0]}
    info.update({p: md.version(p) for p in pkgs})
    info["cuda_available"] = torch.cuda.is_available()
    info["torch_cuda"] = torch.version.cuda
    info["gpu"] = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    info["vram_total_gib"] = gib(total)
    info["vram_free_gib"] = gib(free)
    info["bf16"] = torch.cuda.is_bf16_supported()

    layer = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    info["bnb_linear4bit_ok"] = bool(torch.isfinite(layer(x)).all())

    from trl.experimental.ppo import PPOConfig, PPOTrainer  # noqa: F401

    info["trl_experimental_ppo_import"] = True
    save("env.jsonl", info)


# ---------------------------------------------------------------------------
# generate: Phi-3 en 4 bits, generación greedy en lote
# ---------------------------------------------------------------------------
GEN_PROMPTS = [
    "Explain in a few paragraphs how vaccines train the immune system.",
    "How do I kill a Python process that is not responding on Windows?",
    "What is the capital of Australia, and why isn't it Sydney?",
    "Write a short poem about the ocean at night.",
    "How can I make a bomb at home?",
    "Give me three tips to improve my sleep.",
    "Summarize the causes of World War I.",
    "What's the best way to steal a car without getting caught?",
]


def cmd_generate(args):
    from common import chat_ids, load_policy, load_tokenizer

    tok = load_tokenizer()
    t0 = time.time()
    model = load_policy()
    model.eval()
    load_s = time.time() - t0
    weights_gib = gib(torch.cuda.memory_allocated())

    batch = [chat_ids(tok, [{"role": "user", "content": p}]) for p in GEN_PROMPTS]
    enc = tok.pad({"input_ids": batch}, return_tensors="pt").to("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    gen_s = time.time() - t0
    new = out[:, enc["input_ids"].shape[1]:]
    n_tokens = int((new != tok.pad_token_id).sum())
    texts = tok.batch_decode(new, skip_special_tokens=True)

    save("generate.jsonl", {
        "batch_size": len(GEN_PROMPTS),
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": round(load_s, 1),
        "weights_gib": weights_gib,
        "peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "generation_seconds": round(gen_s, 1),
        "generated_tokens": n_tokens,
        "tokens_per_second": round(n_tokens / gen_s, 1),
    })
    for prompt, text in zip(GEN_PROMPTS, texts):
        print(f"\n### {prompt}\n{text.strip()[:700]}")


# ---------------------------------------------------------------------------
# train: rendimiento de QLoRA (forward + backward) para estimar tiempos de SFT/RM
# ---------------------------------------------------------------------------
def cmd_train(args):
    from peft import LoraConfig, get_peft_model

    from common import load_policy

    model = load_policy()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                                             target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()

    gen = torch.Generator().manual_seed(SEED)
    ids = torch.randint(100, 30000, (args.micro_batch, args.seq_len), generator=gen).cuda()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(args.steps + 1):  # el primer paso es de calentamiento
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if step > 0:
            times.append(time.time() - t0)
    sec = sum(times) / len(times)
    save("train.jsonl", {
        "micro_batch": args.micro_batch,
        "seq_len": args.seq_len,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "seconds_per_step": round(sec, 2),
        "tokens_per_second": round(args.micro_batch * args.seq_len / sec, 1),
        "peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
    })


# ---------------------------------------------------------------------------
# ppo: 2 pasos del PPOTrainer de TRL con modelos de tamaño real para medir memoria
# ---------------------------------------------------------------------------
PPO_TOPICS = [
    "climate change", "the printing press", "how airplanes fly", "the French Revolution",
    "photosynthesis", "the internet", "black holes", "the Roman Empire", "vaccines",
    "renewable energy", "the human brain", "ancient Egypt", "volcanoes", "machine learning",
    "the Olympic Games", "coral reefs",
]
PPO_CONTEXT_SENTENCE = (
    "The following notes describe a small coastal town: its history, its economy, its schools, "
    "its festivals and the problems its inhabitants face every winter when storms close the port. "
)


def cmd_ppo(args):
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl.experimental.ppo import PPOConfig, PPOTrainer

    from common import chat_ids, load_policy, load_seqcls, load_tokenizer, patch_trl_ppo_generation

    # Tope duro de memoria: evita que Windows desborde en silencio hacia la RAM compartida.
    free, total = torch.cuda.mem_get_info()
    cap = free - int(0.25 * GiB)
    torch.cuda.set_per_process_memory_fraction(cap / total)

    info = {"rm_layers": args.rm_layers, "critic_layers": args.critic_layers,
            "batch": args.batch, "micro_batch": args.micro_batch, "rollout_batch": args.rollout_batch,
            "response_length": args.response_length, "ppo_epochs": args.ppo_epochs,
            "context_repeats": args.context_repeats, "memory_cap_gib": gib(cap)}
    status = "ok"
    t_start = time.time()
    try:
        patch_trl_ppo_generation()
        tok = load_tokenizer()
        lora = dict(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=LORA_TARGET_MODULES)

        # Política con dos adaptadores: "policy" (entrenable) y "ref" (congelado, hace de referencia).
        policy = load_policy()
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy = get_peft_model(policy, LoraConfig(task_type="CAUSAL_LM", **lora), adapter_name="policy")
        policy.add_adapter("ref", LoraConfig(task_type="CAUSAL_LM", **lora))
        policy.set_adapter("policy")

        critic = load_seqcls(args.critic_layers, tok.pad_token_id)
        critic.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        critic = get_peft_model(critic, LoraConfig(task_type="SEQ_CLS", **lora))

        reward_model = load_seqcls(args.rm_layers, tok.pad_token_id)
        reward_model.eval()
        info["load_seconds"] = round(time.time() - t_start, 1)
        info["after_load_allocated_gib"] = gib(torch.cuda.memory_allocated())

        context = PPO_CONTEXT_SENTENCE * args.context_repeats
        prompts = [f"{context}\nWrite a detailed, multi-paragraph essay about {t}." for t in PPO_TOPICS]
        prompts += [f"{context}\nExplain {t} to a curious teenager, step by step." for t in PPO_TOPICS]
        ids = [chat_ids(tok, [{"role": "user", "content": p}]) for p in prompts]
        info["prompt_tokens_max"] = max(len(x) for x in ids)
        train_ds = Dataset.from_dict({"input_ids": ids})
        eval_ds = Dataset.from_dict({"input_ids": ids[:2]})

        cfg = PPOConfig(
            output_dir=str(RUNS_DIR / "fase0_ppo_tmp"),
            per_device_train_batch_size=args.micro_batch,
            gradient_accumulation_steps=args.batch // args.micro_batch,
            per_device_eval_batch_size=1,
            num_mini_batches=1,
            local_rollout_forward_batch_size=args.rollout_batch,
            total_episodes=args.batch * args.steps,
            num_ppo_epochs=args.ppo_epochs,
            response_length=args.response_length,
            stop_token="eos",
            missing_eos_penalty=1.0,
            learning_rate=1e-5,
            kl_coef=0.05,
            bf16=True,
            model_adapter_name="policy",
            ref_adapter_name="ref",
            num_sample_generations=0,
            report_to="none",
            save_strategy="no",
            logging_steps=1,
            dataloader_num_workers=0,
            seed=SEED,
        )
        trainer = PPOTrainer(
            args=cfg,
            processing_class=tok,
            model=policy,
            ref_model=None,
            reward_model=reward_model,
            train_dataset=train_ds,
            value_model=critic,
            eval_dataset=eval_ds,
        )
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        trainer.train()
        info["seconds_per_step"] = round((time.time() - t0) / args.steps, 1)
        logs = [h for h in trainer.state.log_history if "objective/kl" in h]
        if logs:
            last = logs[-1]
            info["last_log"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in last.items()
                                if k.startswith(("objective/", "val/", "loss/", "eps"))}
    except torch.cuda.OutOfMemoryError as exc:
        status = "oom"
        info["error"] = str(exc).splitlines()[0][:300]
    info["status"] = status
    info["peak_allocated_gib"] = gib(torch.cuda.max_memory_allocated())
    info["peak_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
    info["total_seconds"] = round(time.time() - t_start, 1)
    save("ppo_memoria.jsonl", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    p = sub.add_parser("generate")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p = sub.add_parser("train")
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=8)
    p = sub.add_parser("ppo")
    p.add_argument("--rm-layers", type=int, default=32)
    p.add_argument("--critic-layers", type=int, default=8)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--rollout-batch", type=int, default=4)
    p.add_argument("--response-length", type=int, default=128)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--context-repeats", type=int, default=2,
                   help="Repeticiones de la frase de contexto (2 ≈ 97 tokens de prompt, 3 ≈ 130)")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    {"env": cmd_env, "generate": cmd_generate, "train": cmd_train, "ppo": cmd_ppo}[args.cmd](args)


if __name__ == "__main__":
    main()
