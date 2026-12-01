"""Fase 4a: modelo de recompensa entrenado con los pares de preferencias de hh-rlhf.

Uso:
    python src/05_train_rm.py                                  # 10.000 pares, 1 época
    python src/05_train_rm.py --max-steps 5 --output-name rm_prueba   # prueba rápida

Es Phi-3 (RM_LAYERS capas, en 4 bits) con una cabeza escalar, entrenado con QLoRA y la pérdida de
Bradley-Terry de TRL: -log σ(r(preferida) - r(rechazada)). Cada secuencia es prompt + respuesta +
<|end|>, igual que las que va a puntuar PPO, de modo que la recompensa se lee siempre en el token
<|end|>. Se valida con 1.000 pares del split de test (data/splits/rm_val.jsonl); la métrica principal
es la precisión por pares (% de pares en que la preferida obtiene más recompensa).
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from trl import RewardConfig, RewardTrainer  # noqa: E402

from common import load_jsonl, load_seqcls, load_tokenizer, tokenize_prompt_completion  # noqa: E402
from config import (  # noqa: E402
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MODELS_DIR,
    RESULTS_DIR,
    RM_LAYERS,
    SEED,
    SPLITS_DIR,
)

MAX_LENGTH = 512


def build_dataset(tok, rows):
    data, skipped = {"chosen_ids": [], "rejected_ids": []}, 0
    for row in rows:
        chosen = tokenize_prompt_completion(tok, row["prompt"], row["chosen"])
        rejected = tokenize_prompt_completion(tok, row["prompt"], row["rejected"])
        if chosen is None or rejected is None or max(len(chosen[0]), len(rejected[0])) > MAX_LENGTH:
            skipped += 1
            continue
        data["chosen_ids"].append(chosen[0])
        data["rejected_ids"].append(rejected[0])
    return Dataset.from_dict(data), skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-name", default="rm")
    parser.add_argument("--layers", type=int, default=RM_LAYERS)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2, help="Pares por pasada (cada par son 2 secuencias)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=None, help="Limitar los pares de validación (pruebas)")
    args = parser.parse_args()

    tok = load_tokenizer(padding_side="right")
    train_ds, skipped_train = build_dataset(tok, load_jsonl(SPLITS_DIR / "rm_train.jsonl"))
    val_rows = load_jsonl(SPLITS_DIR / "rm_val.jsonl")
    eval_ds, skipped_eval = build_dataset(tok, val_rows[:args.eval_pairs] if args.eval_pairs else val_rows)
    print(f"train={len(train_ds)} pares (descartados {skipped_train}) | eval={len(eval_ds)} (descartados {skipped_eval})")

    out_dir = MODELS_DIR / args.output_name
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    eval_every = max(5, total_steps // 5)

    cfg = RewardConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=4,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * total_steps)),
        weight_decay=0.0,
        max_grad_norm=1.0,
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_LENGTH,
        center_rewards_coefficient=0.01,
        logging_steps=10 if total_steps > 20 else 1,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        dataloader_num_workers=0,
    )
    lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=LORA_TARGET_MODULES, task_type="SEQ_CLS")
    model = load_seqcls(args.layers, tok.pad_token_id)
    trainer = RewardTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                            processing_class=tok, peft_config=lora)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Capas: {args.layers} | parámetros entrenables: {trainable:,} de {total:,} ({100 * trainable / total:.2f}%)")

    trainer.train()
    final_eval = trainer.evaluate()
    trainer.save_model(str(out_dir / "final"))

    logs_dir = RESULTS_DIR / "training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "output": str(out_dir / "final"),
        "layers": args.layers,
        "train_pairs": len(train_ds),
        "eval_pairs": len(eval_ds),
        "trainable_params": trainable,
        "total_steps": trainer.state.global_step,
        "effective_batch_pairs": args.batch_size * args.grad_accum,
        "learning_rate": args.learning_rate,
        "final_eval": final_eval,
        "log_history": trainer.state.log_history,
    }
    (logs_dir / f"{args.output_name}_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
