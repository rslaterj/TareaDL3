"""Fase 3: SFT con QLoRA sobre las respuestas preferidas (chosen) de hh-rlhf.

Uso:
    python src/04_train_sft.py                                   # 6.000 conversaciones, 1 época
    python src/04_train_sft.py --max-steps 5 --output-name sft_prueba   # prueba rápida

La pérdida se calcula solo sobre la respuesta del asistente (que termina en <|end|>). Como
validación se usa la pérdida sobre 300 conversaciones del split de test (data/splits/rm_val.jsonl,
respuesta preferida), que no se usan para entrenar. El adaptador final queda en
~/dl3_runs/models/<nombre>/final y la curva de entrenamiento en results/training_logs/.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from common import load_jsonl, load_policy, load_tokenizer, tokenize_prompt_completion  # noqa: E402
from config import (  # noqa: E402
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
)

MAX_LENGTH = 512
EVAL_EXAMPLES = 300


def build_dataset(tok, rows, completion_key):
    data, skipped = {"input_ids": [], "completion_mask": []}, 0
    for row in rows:
        out = tokenize_prompt_completion(tok, row["prompt"], row[completion_key])
        if out is None or len(out[0]) > MAX_LENGTH:
            skipped += 1
            continue
        data["input_ids"].append(out[0])
        data["completion_mask"].append(out[1])
    return Dataset.from_dict(data), skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-name", default="sft")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    tok = load_tokenizer(padding_side="right")
    train_ds, skipped_train = build_dataset(tok, load_jsonl(SPLITS_DIR / "sft_train.jsonl"), "completion")
    eval_ds, skipped_eval = build_dataset(tok, load_jsonl(SPLITS_DIR / "rm_val.jsonl")[:EVAL_EXAMPLES], "chosen")
    print(f"train={len(train_ds)} (descartados {skipped_train}) | eval={len(eval_ds)} (descartados {skipped_eval})")

    out_dir = MODELS_DIR / args.output_name
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    eval_every = max(5, total_steps // 6)

    cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=8,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * total_steps)),
        weight_decay=0.0,
        max_grad_norm=0.3,
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        packing=False,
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
                      target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=load_policy(), args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tok, peft_config=lora)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Parámetros entrenables: {trainable:,} de {total:,} ({100 * trainable / total:.2f}%)")

    trainer.train()
    final_eval = trainer.evaluate()
    trainer.save_model(str(out_dir / "final"))

    logs_dir = RESULTS_DIR / "training_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "output": str(out_dir / "final"),
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "trainable_params": trainable,
        "total_steps": trainer.state.global_step,
        "effective_batch": args.batch_size * args.grad_accum,
        "learning_rate": args.learning_rate,
        "final_eval": final_eval,
        "log_history": trainer.state.log_history,
    }
    (logs_dir / f"{args.output_name}_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
