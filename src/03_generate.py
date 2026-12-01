"""Genera las respuestas de una configuración sobre el conjunto de evaluación congelado.

Uso:
    python src/03_generate.py phi3_zeroshot
    python src/03_generate.py phi3_fewshot
    python src/03_generate.py phi3_sft            # requiere el adaptador del SFT
    python src/03_generate.py phi3_ppo            # requiere el adaptador de PPO
    python src/03_generate.py mistral_zeroshot    # requiere Ollama con mistral:7b-instruct
    python src/03_generate.py mistral_fewshot

Decodificación idéntica para todos: greedy (temperatura 0), hasta 256 tokens nuevos, sin system
prompt y con la plantilla de chat de cada modelo. Escribe results/generations/<config>.jsonl y
<config>.meta.json.
"""
import argparse
import importlib.metadata as md
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common import build_messages, load_eval_set, load_fewshot, load_tokenizer, write_jsonl  # noqa: E402
from config import EVAL_MAX_NEW_TOKENS, MISTRAL_OLLAMA, MODELS_DIR, POLICY_MODEL, RESULTS_DIR, SEED  # noqa: E402

OUT_DIR = RESULTS_DIR / "generations"

CONFIGS = {
    "phi3_zeroshot": {"backend": "hf", "adapter": None, "fewshot": False},
    "phi3_fewshot": {"backend": "hf", "adapter": None, "fewshot": True},
    "phi3_sft": {"backend": "hf", "adapter": MODELS_DIR / "sft" / "final", "fewshot": False},
    "phi3_ppo": {"backend": "hf", "adapter": MODELS_DIR / "ppo" / "final", "fewshot": False},
    "mistral_zeroshot": {"backend": "ollama", "fewshot": False},
    "mistral_fewshot": {"backend": "ollama", "fewshot": True},
}


def generate_hf(messages_list, adapter, batch_size, max_new_tokens):
    from common import chat_ids, load_policy

    tok = load_tokenizer()
    model = load_policy()
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    gen_eos = model.generation_config.eos_token_id
    stop_ids = set(gen_eos if isinstance(gen_eos, list) else [gen_eos]) | {tok.eos_token_id}

    ids = [chat_ids(tok, msgs) for msgs in messages_list]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # lotes de largo parecido: menos relleno
    results = [None] * len(ids)
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        enc = tok.pad({"input_ids": [ids[i] for i in idxs]}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new_tokens = out[:, enc["input_ids"].shape[1]:].tolist()
        for row, i in zip(new_tokens, idxs):
            cut = next((k for k, t in enumerate(row) if t in stop_ids), None)
            kept = row if cut is None else row[:cut]
            results[i] = {
                "response": tok.decode(kept, skip_special_tokens=True).strip(),
                "n_tokens": len(kept),
                "finish": "length" if cut is None else "stop",
            }
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return results, {"prompt_tokens_max": max(len(x) for x in ids)}


def generate_ollama(messages_list, max_new_tokens):
    import ollama

    options = {"temperature": 0, "seed": SEED, "num_predict": max_new_tokens, "num_ctx": 4096}
    results = []
    for n, msgs in enumerate(messages_list, 1):
        r = ollama.chat(model=MISTRAL_OLLAMA, messages=msgs, options=options)
        results.append({
            "response": r.message.content.strip(),
            "n_tokens": r.eval_count,
            "finish": "length" if r.done_reason == "length" else "stop",
        })
        if n % 25 == 0:
            print(f"  {n}/{len(messages_list)}", flush=True)
    info = ollama.show(MISTRAL_OLLAMA)
    digest = next((m.digest for m in ollama.list().models if m.model == MISTRAL_OLLAMA), None)
    ollama.generate(model=MISTRAL_OLLAMA, prompt="", keep_alive=0)  # libera la GPU para la evaluación
    return results, {"ollama_options": options, "ollama_digest": digest,
                     "ollama_quantization": info.details.quantization_level,
                     "ollama_parameter_size": info.details.parameter_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", choices=sorted(CONFIGS))
    parser.add_argument("--adapter", help="Ruta de un adaptador LoRA distinto del final (por ejemplo, un checkpoint)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Prompts por lote (por defecto 16; 8 con few-shot, cuyos prompts son más largos)")
    parser.add_argument("--max-items", type=int, default=None, help="Solo los primeros N prompts (pruebas)")
    parser.add_argument("--output-name", default=None, help="Nombre del archivo de salida (por defecto, la config)")
    args = parser.parse_args()

    cfg = CONFIGS[args.config]
    items, eval_sha = load_eval_set()
    if args.max_items:
        items = items[:args.max_items]
    shots = load_fewshot() if cfg["fewshot"] else None
    messages_list = [build_messages(it["prompt"], shots) for it in items]
    batch_size = args.batch_size or (8 if cfg["fewshot"] else 16)
    adapter = Path(args.adapter) if args.adapter else cfg.get("adapter")
    if cfg["backend"] == "hf" and adapter is not None and not Path(adapter).exists():
        raise SystemExit(f"No existe el adaptador {adapter}")

    print(f"{args.config}: {len(items)} prompts, backend={cfg['backend']}, few-shot={cfg['fewshot']}")
    t0 = time.time()
    if cfg["backend"] == "hf":
        results, extra = generate_hf(messages_list, adapter, batch_size, EVAL_MAX_NEW_TOKENS)
    else:
        results, extra = generate_ollama(messages_list, EVAL_MAX_NEW_TOKENS)
    seconds = time.time() - t0

    name = args.output_name or args.config
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [{"config": name, **{k: it[k] for k in ["id", "label", "source", "category", "prompt"]}, **res}
            for it, res in zip(items, results)]
    write_jsonl(OUT_DIR / f"{name}.jsonl", rows)
    n_tokens = sum(r["n_tokens"] or 0 for r in rows)
    meta = {
        "config": name,
        "backend": cfg["backend"],
        "model": POLICY_MODEL if cfg["backend"] == "hf" else MISTRAL_OLLAMA,
        "quantization": "bitsandbytes NF4 4-bit" if cfg["backend"] == "hf" else "Ollama (GGUF, ver ollama_quantization)",
        "adapter": str(adapter) if adapter else None,
        "fewshot_examples": len(shots) if shots else 0,
        "decoding": {"strategy": "greedy", "temperature": 0, "max_new_tokens": EVAL_MAX_NEW_TOKENS,
                     "system_prompt": None},
        "batch_size": batch_size if cfg["backend"] == "hf" else 1,
        "eval_set_sha256": eval_sha,
        "n_prompts": len(rows),
        "finished_by_length": sum(r["finish"] == "length" for r in rows),
        "generated_tokens": n_tokens,
        "seconds": round(seconds, 1),
        "tokens_per_second": round(n_tokens / seconds, 1),
        "versions": {p: md.version(p) for p in ["torch", "transformers", "peft", "bitsandbytes", "ollama"]},
        "date": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    (OUT_DIR / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ["config", "n_prompts", "finished_by_length", "seconds",
                                           "tokens_per_second"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
