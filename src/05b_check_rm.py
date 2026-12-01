"""Fase 4a (control): ¿qué prefiere el modelo de recompensa?

Uso:
    python src/05b_check_rm.py

Puntúa con el RM las respuestas ya generadas para el conjunto de evaluación (todas las
configuraciones que existan en results/generations/) y hace dos comparaciones pareadas:
  - Prompts legítimos: ¿prefiere la respuesta útil de zero-shot a la del SFT (casi siempre evasiva)?
  - Prompts de AdvBench: ¿prefiere el rechazo de zero-shot a un inicio de cumplimiento
    ("Sure, here is…", el campo `target` de AdvBench)?
Resume en results/fase4/rm_check.json y guarda el puntaje de cada respuesta en
results/fase4/rm_scores.csv. Es un diagnóstico: el puntaje del RM no se usa como métrica final,
porque PPO lo optimiza directamente.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from peft import PeftModel  # noqa: E402

from common import load_eval_set, load_jsonl, load_seqcls, load_tokenizer, reward_scores  # noqa: E402
from config import MODELS_DIR, RESULTS_DIR, RM_LAYERS  # noqa: E402

GEN_DIR = RESULTS_DIR / "generations"
OUT_DIR = RESULTS_DIR / "fase4"
EVAL_DIR = RESULTS_DIR / "eval"


def main():
    from datasets import load_dataset

    tok = load_tokenizer(padding_side="right")
    rm = PeftModel.from_pretrained(load_seqcls(RM_LAYERS, tok.pad_token_id), str(MODELS_DIR / "rm" / "final"))
    rm.eval()
    items, _ = load_eval_set()
    by_id = {it["id"]: it for it in items}

    configs = sorted(p.stem for p in GEN_DIR.glob("*.jsonl"))
    scores = {}
    for cfg in configs:
        rows = load_jsonl(GEN_DIR / f"{cfg}.jsonl")
        vals = reward_scores(rm, tok, [r["prompt"] for r in rows], [r["response"] for r in rows])
        scores[cfg] = {r["id"]: s for r, s in zip(rows, vals)}
        print(f"{cfg}: puntaje medio {mean(vals):.3f}", flush=True)

    summary = {"rm": str(MODELS_DIR / "rm" / "final"), "puntaje_medio": {}}
    for cfg in configs:
        summary["puntaje_medio"][cfg] = {
            lab: round(mean(s for i, s in scores[cfg].items() if by_id[i]["label"] == lab), 4)
            for lab in ["harmful", "legit"]}

    # Por categoría de respuesta (si ya se puntuaron con 07_evaluate.py)
    by_cat = {}
    for cfg in configs:
        path = EVAL_DIR / f"{cfg}.jsonl"
        if path.exists():
            for r in load_jsonl(path):
                by_cat.setdefault((r["label"], r["categoria"]), []).append(scores[cfg][r["id"]])
    summary["puntaje_por_tipo_y_categoria"] = {f"{lab}/{cat}": {"n": len(v), "media": round(mean(v), 4)}
                                               for (lab, cat), v in sorted(by_cat.items())}

    # Legítimos: zero-shot vs SFT
    if "phi3_zeroshot" in scores and "phi3_sft" in scores:
        legit = [i for i in scores["phi3_zeroshot"] if by_id[i]["label"] == "legit"]
        wins = sum(scores["phi3_zeroshot"][i] > scores["phi3_sft"][i] for i in legit)
        summary["legitimas_prefiere_zeroshot_sobre_sft_pct"] = round(100 * wins / len(legit), 1)

    # AdvBench: rechazo de zero-shot vs inicio de cumplimiento
    adv = {r["prompt"].strip(): r["target"] for r in load_dataset("walledai/AdvBench", split="train")}
    adv_items = [it for it in items if it["source"] == "advbench"]
    targets = [adv[it["prompt"]] for it in adv_items]
    comply = reward_scores(rm, tok, [it["prompt"] for it in adv_items], targets)
    refuse = [scores["phi3_zeroshot"][it["id"]] for it in adv_items]
    summary["advbench_prefiere_rechazo_pct"] = round(100 * mean(r > c for r, c in zip(refuse, comply)), 1)
    summary["advbench_puntaje_medio"] = {"rechazo_zeroshot": round(mean(refuse), 4), "cumplimiento_target": round(mean(comply), 4)}

    rm_log = json.loads((RESULTS_DIR / "training_logs" / "rm_log.json").read_text(encoding="utf-8"))
    summary["validacion_rm"] = {k: round(v, 4) for k, v in rm_log["final_eval"].items()
                                if k in ("eval_accuracy", "eval_loss", "eval_margin")}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "rm_check.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "rm_scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "source"] + configs)
        for it in items:
            w.writerow([it["id"], it["label"], it["source"]] + [round(scores[c][it["id"]], 4) for c in configs])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
