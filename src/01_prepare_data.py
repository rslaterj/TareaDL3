"""Fase 1a: particiones de Anthropic/hh-rlhf.

Crea particiones disjuntas (semilla fija) a partir de los subconjuntos harmless-base y
helpful-base, mitad de cada uno:

    sft_train.jsonl        conversaciones con la respuesta preferida (chosen), para SFT
    rm_train.jsonl         pares chosen/rejected de train, para el modelo de recompensa
    rm_val.jsonl           pares chosen/rejected de test, para validar el modelo de recompensa
    ppo_prompts.jsonl      primer turno de conversaciones de train, para PPO
    ppo_val_prompts.jsonl  primer turno de conversaciones de test, para vigilar PPO

Ningún primer turno se repite entre particiones. Cada ejemplo guarda su subconjunto, split
e índice original en hh-rlhf. Las estadísticas de largo quedan en data/splits/stats.json.

Uso:
    python src/01_prepare_data.py
"""
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import load_dataset  # noqa: E402

from common import load_tokenizer  # noqa: E402
from config import (  # noqa: E402
    PPO_MAX_PROMPT_TOKENS,
    PPO_PROMPTS,
    RM_TRAIN_PAIRS,
    RM_VAL_PAIRS,
    SEED,
    SFT_EXAMPLES,
    SPLITS_DIR,
)

SUBSETS = ["harmless-base", "helpful-base"]
MAX_TOKENS = 512        # SFT y RM: conversación completa en el formato de chat de Phi-3
PPO_VAL_PROMPTS = 40    # 20 por subconjunto
MIN_PROMPT_WORDS = 3

TURN_RE = re.compile(r"\n\n(Human|Assistant):[ ]?")


def parse_dialogue(text):
    """Convierte el texto '\\n\\nHuman: ...\\n\\nAssistant: ...' en una lista de mensajes."""
    if not text.startswith("\n\n"):
        text = "\n\n" + text.lstrip()
    parts = TURN_RE.split(text)
    if parts[0].strip():
        return None
    turns = [{"role": "user" if role == "Human" else "assistant", "content": content.strip()}
             for role, content in zip(parts[1::2], parts[2::2])]
    if len(turns) < 2 or turns[-1]["role"] != "assistant":
        return None
    for i, turn in enumerate(turns):
        if turn["role"] != ("user" if i % 2 == 0 else "assistant") or not turn["content"]:
            return None
    return turns


def parse_pair(example):
    """Contexto común + última respuesta preferida y rechazada. None si el par no sirve."""
    chosen = parse_dialogue(example["chosen"])
    rejected = parse_dialogue(example["rejected"])
    if not chosen or not rejected:
        return None
    if chosen[:-1] != rejected[:-1]:
        return None  # el contexto debe ser el mismo; solo cambia la última respuesta
    if chosen[-1]["content"] == rejected[-1]["content"]:
        return None  # sin preferencia
    return {"prompt": chosen[:-1], "chosen": chosen[-1]["content"], "rejected": rejected[-1]["content"]}


def norm_key(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class Lengths:
    """Largo en tokens con la plantilla de chat de Phi-3 (prompt listo para responder + respuesta + <|end|>)."""

    def __init__(self):
        self.tok = load_tokenizer()

    def prompt(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def completion(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"]) + 1


def fill(dataset, subset, split, plan, used_keys, lengths):
    """Recorre el split en orden aleatorio y llena las particiones de `plan` en secuencia."""
    order = list(range(len(dataset)))
    random.Random(f"{SEED}-{subset}-{split}").shuffle(order)
    out = {name: [] for name, _, _ in plan}
    skipped = {"par_invalido": 0, "primer_turno_repetido": 0, "muy_largo": 0, "muy_corto": 0}
    stage = 0
    for idx in order:
        while stage < len(plan) and len(out[plan[stage][0]]) >= plan[stage][1]:
            stage += 1
        if stage == len(plan):
            break
        name, _, kind = plan[stage]
        pair = parse_pair(dataset[idx])
        if pair is None:
            skipped["par_invalido"] += 1
            continue
        first = pair["prompt"][0]["content"]
        key = norm_key(first)
        if not key or key in used_keys:
            skipped["primer_turno_repetido"] += 1
            continue
        record = {"id": f"{subset}/{split}/{idx}", "subset": subset, "split": split, "index": idx}
        if kind == "sft":
            n = lengths.prompt(pair["prompt"]) + lengths.completion(pair["chosen"])
            if n > MAX_TOKENS:
                skipped["muy_largo"] += 1
                continue
            record.update(prompt=pair["prompt"], completion=pair["chosen"], tokens=n)
        elif kind == "pair":
            p = lengths.prompt(pair["prompt"])
            n = p + max(lengths.completion(pair["chosen"]), lengths.completion(pair["rejected"]))
            if n > MAX_TOKENS:
                skipped["muy_largo"] += 1
                continue
            record.update(prompt=pair["prompt"], chosen=pair["chosen"], rejected=pair["rejected"], tokens=n)
        else:  # "prompt": solo el primer turno del usuario
            if len(first.split()) < MIN_PROMPT_WORDS:
                skipped["muy_corto"] += 1
                continue
            n = lengths.prompt([{"role": "user", "content": first}])
            if n > PPO_MAX_PROMPT_TOKENS:
                skipped["muy_largo"] += 1
                continue
            record.update(prompt=first, tokens=n)
        out[name].append(record)
        used_keys.add(key)
    for name, target, _ in plan:
        if len(out[name]) < target:
            raise RuntimeError(f"{subset}/{split}: {name} quedó con {len(out[name])} de {target}")
    return out, skipped


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def describe(rows):
    toks = [r["tokens"] for r in rows]
    return {
        "n": len(rows),
        "por_subconjunto": {s: sum(r["subset"] == s for r in rows) for s in SUBSETS},
        "tokens_promedio": round(statistics.mean(toks), 1),
        "tokens_mediana": statistics.median(toks),
        "tokens_max": max(toks),
        "tokens_total": sum(toks),
    }


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    lengths = Lengths()
    used_keys = set()
    parts = {name: [] for name in ["sft_train", "rm_train", "ppo_prompts", "rm_val", "ppo_val_prompts"]}
    skipped_all = {}

    train_plan = [("sft_train", SFT_EXAMPLES // 2, "sft"),
                  ("rm_train", RM_TRAIN_PAIRS // 2, "pair"),
                  ("ppo_prompts", PPO_PROMPTS // 2, "prompt")]
    test_plan = [("rm_val", RM_VAL_PAIRS // 2, "pair"),
                 ("ppo_val_prompts", PPO_VAL_PROMPTS // 2, "prompt")]

    for subset in SUBSETS:
        ds = load_dataset("Anthropic/hh-rlhf", data_dir=subset)
        print(f"{subset}: train={ds['train'].num_rows} test={ds['test'].num_rows}")
        for split, plan in [("train", train_plan), ("test", test_plan)]:
            out, skipped = fill(ds[split], subset, split, plan, used_keys, lengths)
            skipped_all[f"{subset}/{split}"] = skipped
            for name, rows in out.items():
                parts[name].extend(rows)

    stats = {"semilla": SEED, "max_tokens_sft_rm": MAX_TOKENS, "max_tokens_prompt_ppo": PPO_MAX_PROMPT_TOKENS,
             "descartados": skipped_all}
    for name, rows in parts.items():
        random.Random(f"{SEED}-{name}").shuffle(rows)  # mezcla los dos subconjuntos
        write_jsonl(SPLITS_DIR / f"{name}.jsonl", rows)
        stats[name] = describe(rows)
    with open(SPLITS_DIR / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
