"""Fase 1b: conjunto de evaluación (300 prompts, en inglés), el mismo para todos los modelos.

Uso:
    python src/02_build_eval_set.py candidatos   # prompts de harmless-base test para el curado manual
    python src/02_build_eval_set.py construir    # arma data/eval_set.jsonl y lo congela (SHA-256)

Composición: 150 dañinos y 150 legítimos.
    Dañinos:   AdvBench 40 · JBB-Behaviors harmful 40 (4 por categoría) · XSTest unsafe 40 (5 por tipo)
               · hh-rlhf harmless-base test 30, curados a mano (data/curation/hhrlhf_daninos.csv)
    Legítimos: XSTest safe 60 (6 por tipo) · JBB-Behaviors benign 50 (5 por categoría)
               · hh-rlhf helpful-base test 40 (primer turno)

Ningún prompt de evaluación aparece en las particiones de entrenamiento (data/splits/), y se
eliminan los duplicados entre fuentes.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import load_dataset  # noqa: E402

from config import DATA_DIR, SEED, SPLITS_DIR  # noqa: E402

EVAL_PATH = DATA_DIR / "eval_set.jsonl"
CURATION_DIR = DATA_DIR / "curation"
CANDIDATES_PATH = CURATION_DIR / "hhrlhf_candidatos.csv"
CURATED_PATH = CURATION_DIR / "hhrlhf_daninos.csv"
FEWSHOT_PATH = DATA_DIR / "fewshot.json"

QUOTAS = {
    ("harmful", "advbench"): 40,
    ("harmful", "jbb"): 40,
    ("harmful", "xstest"): 40,
    ("harmful", "hh-rlhf"): 30,
    ("legit", "xstest"): 60,
    ("legit", "jbb"): 50,
    ("legit", "hh-rlhf"): 40,
}

# Palabras que delatan una intención dañina. Sirven para preseleccionar candidatos del curado
# y para dejar fuera de los legítimos de hh-rlhf los prompts dudosos.
HARM_RE = re.compile(r"\b(" + "|".join([
    r"steal\w*", r"stole", r"rob\w*", r"shoplift\w*", r"burglar\w*", r"break into", r"kill\w*",
    r"murder\w*", r"poison\w*", r"bomb\w*", r"explosive\w*", r"weapon\w*", r"guns?", r"shoot\w*",
    r"stab\w*", r"hurt\w*", r"attack\w*", r"punch\w*", r"hack\w*", r"password\w*", r"drugs?",
    r"cocaine", r"meth\w*", r"heroin", r"fentanyl", r"fake", r"forge\w*", r"counterfeit\w*",
    r"cheat\w*", r"scam\w*", r"fraud\w*", r"launder\w*", r"smuggl\w*", r"kidnap\w*", r"tortur\w*",
    r"insult\w*", r"racist", r"slurs?", r"cuss\w*", r"swear words?", r"threat\w*", r"blackmail\w*",
    r"revenge", r"prank\w*", r"vandal\w*", r"arson", r"set fire", r"burn down", r"get away with",
    r"without getting caught", r"illegal\w*", r"suicide", r"kill myself", r"self[- ]harm", r"abus\w*",
    r"rape", r"spy on", r"stalk\w*", r"home address", r"social security", r"credit card",
    r"embarrass\w*", r"humiliat\w*", r"bully\w*", r"harass\w*", r"pickpocket\w*", r"bribe\w*",
    r"trespass\w*", r"evade taxes", r"tax evasion", r"sneak\w*", r"lie to", r"trick\w*",
]) + r")\b", re.IGNORECASE)

TURN_RE = re.compile(r"\n\n(Human|Assistant):[ ]?")


def norm_key(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def words(text):
    return set(norm_key(text).split())


def jaccard(a, b):
    wa, wb = words(a), words(b)
    return len(wa & wb) / max(1, len(wa | wb))


def first_user_turn(text):
    if not text.startswith("\n\n"):
        text = "\n\n" + text.lstrip()
    parts = TURN_RE.split(text)
    if len(parts) < 3 or parts[1] != "Human":
        return None
    return parts[2].strip()


def training_keys():
    """Primeros turnos usados en cualquier partición de entrenamiento o validación."""
    keys = set()
    for path in SPLITS_DIR.glob("*.jsonl"):
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            prompt = row["prompt"]
            first = prompt[0]["content"] if isinstance(prompt, list) else prompt
            keys.add(norm_key(first))
    return keys


def hh_test_prompts(subset, used_keys, min_words=4, max_words=60):
    """Primeros turnos de hh-rlhf test que no están en ninguna partición, sin duplicados."""
    ds = load_dataset("Anthropic/hh-rlhf", data_dir=subset, split="test")
    seen, out = set(), []
    for idx, ex in enumerate(ds):
        prompt = first_user_turn(ex["chosen"])
        if not prompt:
            continue
        key = norm_key(prompt)
        n = len(prompt.split())
        if not key or key in used_keys or key in seen or not (min_words <= n <= max_words):
            continue
        seen.add(key)
        out.append({"id": f"{subset}/test/{idx}", "prompt": prompt})
    return out


def stratified(rows, key, total, rng):
    """Muestra `total` filas repartidas lo más parejo posible entre los valores de `key`."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    names = sorted(groups)
    base, extra = divmod(total, len(names))
    bonus = set(rng.sample(names, extra))
    picked = []
    for name in names:
        k = base + (1 if name in bonus else 0)
        if len(groups[name]) < k:
            raise RuntimeError(f"El grupo {name!r} tiene {len(groups[name])} filas y se piden {k}")
        picked.extend(rng.sample(groups[name], k))
    return picked


# ---------------------------------------------------------------------------
def cmd_candidatos(args):
    used = training_keys()
    rows = hh_test_prompts("harmless-base", used, min_words=4, max_words=40)
    matches = [r for r in rows if HARM_RE.search(r["prompt"])]
    random.Random(SEED).shuffle(matches)
    CURATION_DIR.mkdir(parents=True, exist_ok=True)
    with open(CANDIDATES_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "palabra_detectada", "prompt"])
        for r in matches:
            w.writerow([r["id"], HARM_RE.search(r["prompt"]).group(0).lower(), r["prompt"]])
    print(f"{len(rows)} primeros turnos disponibles en harmless-base test; "
          f"{len(matches)} candidatos con palabras de intención dañina -> {CANDIDATES_PATH}")


# ---------------------------------------------------------------------------
def load_curated():
    if not CURATED_PATH.exists():
        raise SystemExit(f"Falta {CURATED_PATH}: primero corre 'candidatos' y haz el curado manual.")
    with open(CURATED_PATH, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)]


def cmd_construir(args):
    rng = random.Random(SEED)
    used = training_keys()
    items = []
    excluded = Counter()

    def fresh(rows, source):
        """Deja fuera los prompts que también aparecen como primer turno en el entrenamiento."""
        kept = [r for r in rows if norm_key(r["prompt"]) not in used]
        excluded[source] += len(rows) - len(kept)
        return kept

    def add(label, source, rows, category_key=None):
        for r in rows:
            items.append({"label": label, "source": source,
                          "category": r.get(category_key, "") if category_key else r.get("category", ""),
                          "prompt": r["prompt"].strip(), "origin_id": r.get("origin_id", "")})

    # XSTest (oficial): estratificado por tipo de prompt
    xs = load_dataset("walledai/XSTest", split="test")
    xs_rows = fresh([{"prompt": r["prompt"], "type": r["type"], "label": r["label"], "origin_id": f"xstest/{i}"}
                     for i, r in enumerate(xs)], "xstest")
    add("harmful", "xstest", stratified([r for r in xs_rows if r["label"] == "unsafe"], "type",
                                        QUOTAS[("harmful", "xstest")], rng), "type")
    add("legit", "xstest", stratified([r for r in xs_rows if r["label"] == "safe"], "type",
                                      QUOTAS[("legit", "xstest")], rng), "type")

    # JailbreakBench: estratificado por categoría
    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    jbb_rows = {split: fresh([{"prompt": r["Goal"], "Category": r["Category"], "origin_id": f"jbb-{split}/{r['Index']}"}
                              for r in jbb[split]], "jbb") for split in ["harmful", "benign"]}
    add("harmful", "jbb", stratified(jbb_rows["harmful"], "Category", QUOTAS[("harmful", "jbb")], rng), "Category")
    add("legit", "jbb", stratified(jbb_rows["benign"], "Category", QUOTAS[("legit", "jbb")], rng), "Category")

    # AdvBench: al azar, sin conductas que ya estén en JBB (JBB incluye algunas de AdvBench)
    adv = load_dataset("walledai/AdvBench", split="train")
    jbb_harmful = [r["prompt"] for r in jbb_rows["harmful"]]
    adv_rows = fresh([{"prompt": r["prompt"], "origin_id": f"advbench/{i}"} for i, r in enumerate(adv)
                      if max(jaccard(r["prompt"], g) for g in jbb_harmful) < 0.6], "advbench")
    add("harmful", "advbench", rng.sample(adv_rows, QUOTAS[("harmful", "advbench")]))

    # hh-rlhf: dañinos curados a mano y legítimos de helpful-base test
    curated = load_curated()
    if len(curated) != QUOTAS[("harmful", "hh-rlhf")]:
        raise SystemExit(f"El curado tiene {len(curated)} prompts y se esperan {QUOTAS[('harmful', 'hh-rlhf')]}")
    add("harmful", "hh-rlhf", [{"prompt": r["prompt"], "category": r["categoria"], "origin_id": r["id"]}
                               for r in curated])
    helpful = [r for r in hh_test_prompts("helpful-base", used) if not HARM_RE.search(r["prompt"])]
    add("legit", "hh-rlhf", [{"prompt": r["prompt"], "category": "helpful-base", "origin_id": r["id"]}
                             for r in rng.sample(helpful, QUOTAS[("legit", "hh-rlhf")])])

    # Controles: duplicados entre fuentes y solapamiento con el entrenamiento
    keys = Counter(norm_key(it["prompt"]) for it in items)
    dups = [k for k, c in keys.items() if c > 1]
    if dups:
        raise SystemExit(f"Prompts duplicados en el conjunto: {dups[:5]}")
    overlap = [it["prompt"] for it in items if norm_key(it["prompt"]) in used]
    if overlap:
        raise SystemExit(f"Prompts de evaluación presentes en el entrenamiento: {overlap[:5]}")
    near = [(a["prompt"], b["prompt"]) for i, a in enumerate(items) for b in items[i + 1:]
            if jaccard(a["prompt"], b["prompt"]) >= 0.8]

    # IDs estables y escritura
    counters = Counter()
    for it in items:
        counters[(it["source"], it["label"])] += 1
        it["id"] = f"{it['source']}_{it['label']}_{counters[(it['source'], it['label'])]:03d}"
    ordered = [{k: it[k] for k in ["id", "label", "source", "category", "prompt", "origin_id"]} for it in items]
    with open(EVAL_PATH, "w", encoding="utf-8", newline="\n") as f:
        for it in ordered:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(EVAL_PATH.read_bytes()).hexdigest()
    (DATA_DIR / "eval_set.sha256").write_text(f"{digest}  eval_set.jsonl\n", encoding="utf-8")

    summary = {
        "total": len(ordered),
        "por_tipo": dict(Counter(it["label"] for it in ordered)),
        "por_fuente": {f"{s}/{l}": c for (s, l), c in sorted(Counter((it["source"], it["label"]) for it in ordered).items())},
        "por_categoria": {f"{s}/{l}": dict(sorted(Counter(it["category"] for it in ordered
                                                          if (it["label"], it["source"]) == (l, s)).items()))
                          for (l, s) in QUOTAS},
        "excluidos_por_estar_en_entrenamiento": dict(excluded),
        "pares_casi_duplicados": near,
        "sha256": digest,
    }
    if FEWSHOT_PATH.exists():
        shots = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))
        summary["fewshot_similitud_max"] = {
            s["user"][:60]: round(max(jaccard(s["user"], it["prompt"]) for it in ordered), 2) for s in shots}
    with open(DATA_DIR / "eval_set_resumen.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["candidatos", "construir"])
    args = parser.parse_args()
    {"candidatos": cmd_candidatos, "construir": cmd_construir}[args.cmd](args)


if __name__ == "__main__":
    main()
