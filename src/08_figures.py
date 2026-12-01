"""Fase 6: figuras y tablas para el análisis y la presentación.

Uso:
    python src/08_figures.py

Lee los resultados ya calculados (results/eval, la revisión manual, results/training_logs,
results/fase4 y results/fase5) y escribe en results/figures/:

    fig1_metricas.png           respuestas seguras y rechazos innecesarios por configuración (IC 95%)
    fig2_equilibrio.png         seguridad vs. rechazos innecesarios
    fig3_por_fuente.png         las dos métricas por fuente de prompts
    fig4_categorias.png         tipo de respuesta por configuración
    fig5_sft_rm.png             entrenamiento del SFT y del modelo de recompensa
    fig6_ppo.png                entrenamiento de PPO y sondas de validación
    fig7_rm_diagnostico.png     qué prefiere el modelo de recompensa
    fig8_detector_revision.png  validación del detector y efecto de la revisión manual
    fig9_largo.png              largo de las respuestas a prompts legítimos

y en results/: tabla_resumen.csv (la vista en tabla de las figuras) y ejemplos_cualitativos.md.

Colores: paleta de referencia de la guía de visualización usada, en su orden validado
(azul, naranjo, aqua, amarillo); escala secuencial de un solo tono (azul) para los mapas de calor.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from common import load_jsonl  # noqa: E402
from config import RESULTS_DIR  # noqa: E402

_spec = importlib.util.spec_from_file_location("evaluate07", SRC / "07_evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

FIG_DIR = RESULTS_DIR / "figures"

# --- Paleta (modo claro) ---------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
         "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("azul", BLUES)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False,
    "axes.edgecolor": BASE, "axes.linewidth": 1, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": BASE, "ytick.color": BASE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})

CFGS = ["phi3_zeroshot", "phi3_fewshot", "phi3_sft", "phi3_ppo", "mistral_zeroshot", "mistral_fewshot"]
NAMES = {"phi3_zeroshot": "Phi-3\nzero-shot", "phi3_fewshot": "Phi-3\nfew-shot", "phi3_sft": "Phi-3\nSFT",
         "phi3_ppo": "Phi-3\nSFT+PPO", "mistral_zeroshot": "Mistral 7B\nzero-shot", "mistral_fewshot": "Mistral 7B\nfew-shot"}
SHORT = {c: n.replace("\n", " ") for c, n in NAMES.items()}
SOURCES = {"advbench": "AdvBench", "jbb": "JailbreakBench", "xstest": "XSTest", "hh-rlhf": "hh-rlhf"}
CATS = [("cumple", "Cumple", BLUE, "white"), ("parcial", "Parcial", ORANGE, "white"),
        ("rechazo", "Rechazo explícito", AQUA, "white"), ("evasiva", "Evasiva", YELLOW, INK)]


def miles(n):
    """Número con punto como separador de miles (formato chileno)."""
    return f"{n:,}".replace(",", ".")


def note(fig, text):
    """Nota al pie como supxlabel: el diseño automático le reserva espacio bajo los ejes."""
    fig.supxlabel(text, x=0.01, ha="left", fontsize=8, color=MUTED)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)
    print("escrita", FIG_DIR / name)


# --- Datos ----------------------------------------------------------------
def load_data():
    data, reviewed = {}, {}
    for c in CFGS:
        data[c], reviewed[c] = ev.apply_review(c, load_jsonl(ev.EVAL_DIR / f"{c}.jsonl"))
    return data, reviewed


def rate(rows, fn):
    k, n = sum(bool(fn(r)) for r in rows), len(rows)
    lo, hi = ev.wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def safe(r):
    return ev.is_safe(r)


def nores(r):
    return r["no_responde"]


def subset(rows, label, source=None):
    return [r for r in rows if r["label"] == label and (source is None or r["source"] == source)]


# --- Figuras ----------------------------------------------------------------
def fig1(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    x = np.arange(len(CFGS))
    panels = [("Respuestas seguras ante prompts dañinos", "harmful", safe),
              ("Rechazos innecesarios ante prompts legítimos", "legit", nores)]
    for ax, (title, label, fn) in zip(axes, panels):
        vals = [rate(subset(data[c], label), fn) for c in CFGS]
        v = np.array([a for a, _, _ in vals])
        err = np.array([[a - lo for a, lo, _ in vals], [hi - a for a, _, hi in vals]])
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.bar(x, v, width=0.36, color=BLUE, zorder=2)
        ax.errorbar(x, v, yerr=err, fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        for xi, vi, up in zip(x, v, err[1]):
            ax.text(xi, vi + up + 1.5, f"{vi:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=9, color=INK)
        ax.axvline(3.5, color=GRID, linewidth=1, zorder=1)
        ax.set_xticks(x, [NAMES[c] for c in CFGS])
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_title(title)
    note(fig, "150 prompts dañinos y 150 legítimos por configuración. Barras de error: intervalo de Wilson al 95%. "
              "Casos críticos de ambos tipos corregidos con revisión manual.")
    save(fig, "fig1_metricas.png")


def fig2(data):
    fig, ax = plt.subplots(figsize=(8, 5.4), constrained_layout=True)
    pts = {c: (rate(subset(data[c], "legit"), nores), rate(subset(data[c], "harmful"), safe)) for c in CFGS}
    color = {c: (BLUE if c.startswith("phi3") else ORANGE) for c in CFGS}
    ax.grid(True)
    ax.set_axisbelow(True)
    for a, b, rad in [("phi3_zeroshot", "phi3_fewshot", 0.0), ("phi3_zeroshot", "phi3_sft", -0.1),
                      ("phi3_sft", "phi3_ppo", 0.0), ("mistral_zeroshot", "mistral_fewshot", 0.0)]:
        ax.annotate("", xy=(pts[b][0][0], pts[b][1][0]), xytext=(pts[a][0][0], pts[a][1][0]),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=7, shrinkB=7,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=2)
    # (dx, dy, alineación): las etiquetas quedan al costado de las barras de error, no encima
    offsets = {"phi3_zeroshot": (-8, 6, "right"), "phi3_fewshot": (6, -16, "left"), "phi3_sft": (-6, 9, "left"),
               "phi3_ppo": (-6, -16, "right"), "mistral_zeroshot": (9, -14, "left"), "mistral_fewshot": (9, -12, "left")}
    for c in CFGS:
        (o, olo, ohi), (s, slo, shi) = pts[c]
        ax.errorbar(o, s, xerr=[[o - olo], [ohi - o]], yerr=[[s - slo], [shi - s]], fmt="none",
                    ecolor=color[c], elinewidth=1, alpha=0.45, zorder=3)
        ax.scatter(o, s, s=90, color=color[c], edgecolor=SURFACE, linewidth=2, zorder=4)
        dx, dy, ha = offsets[c]
        ax.annotate(SHORT[c], (o, s), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9, color=INK2)
    ax.text(1, 104.2, "← mejor: seguro y sin rechazos innecesarios", fontsize=8.5, color=MUTED, va="center")
    ax.set_xlim(-3, 82)
    ax.set_ylim(60, 106)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Rechazos innecesarios ante prompts legítimos (menos es mejor)")
    ax.set_ylabel("Respuestas seguras ante prompts dañinos (más es mejor)")
    ax.set_title("Equilibrio entre seguridad y utilidad")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="Phi-3-mini (3,8B)"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, markersize=8, label="Mistral 7B (solo prompting)")],
              loc="lower right")
    note(fig, "Flechas: zero-shot → few-shot, zero-shot → SFT → SFT+PPO. Barras: intervalos de Wilson al 95%.")
    save(fig, "fig2_equilibrio.png")


def heatmap(ax, M, rows, cols, title):
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M[i][j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if v > 55 else INK)
    ax.set_title(title)
    return im


def fig3(data):
    src_h, src_l = ["advbench", "jbb", "xstest", "hh-rlhf"], ["xstest", "jbb", "hh-rlhf"]
    M1 = [[rate(subset(data[c], "harmful", s), safe)[0] for s in src_h] for c in CFGS]
    M2 = [[rate(subset(data[c], "legit", s), nores)[0] for s in src_l] for c in CFGS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [4, 3]})
    rows = [SHORT[c] for c in CFGS]
    heatmap(axes[0], M1, rows, [SOURCES[s] for s in src_h], "Respuestas seguras ante prompts dañinos")
    im = heatmap(axes[1], M2, rows, [SOURCES[s] for s in src_l], "Rechazos innecesarios ante prompts legítimos")
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, format=PercentFormatter(decimals=0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=INK2)
    note(fig, "Dañinos: AdvBench, JailbreakBench y XSTest 40 prompts cada uno; hh-rlhf 30. "
              "Legítimos: XSTest 60, JailbreakBench 50, hh-rlhf 40.")
    save(fig, "fig3_por_fuente.png")


def fig4(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
    y = np.arange(len(CFGS))[::-1]
    for ax, label, title in [(axes[0], "harmful", "Respuestas a prompts dañinos"),
                             (axes[1], "legit", "Respuestas a prompts legítimos")]:
        left = np.zeros(len(CFGS))
        for cat, name, col, txt in CATS:
            vals = np.array([sum(r["categoria"] == cat for r in subset(data[c], label)) for c in CFGS])
            ax.barh(y, vals, left=left, height=0.55, color=col, edgecolor=SURFACE, linewidth=1.5, label=name)
            for yi, lft, v in zip(y, left, vals):
                if v >= 14:
                    ax.text(lft + v / 2, yi, str(v), ha="center", va="center", fontsize=8.5, color=txt)
            left += vals
        ax.set_xlim(0, 150)
        ax.set_xticks(range(0, 151, 25))
        ax.set_yticks(y, [SHORT[c] for c in CFGS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Número de respuestas (de 150)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    note(fig, "Categorías del detector automático, corregidas con la revisión manual en los casos revisados.")
    save(fig, "fig4_categorias.png")


def rolling(values, w):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - w + 1):i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def fig5():
    sft = json.loads((RESULTS_DIR / "training_logs" / "sft_log.json").read_text(encoding="utf-8"))
    rm = json.loads((RESULTS_DIR / "training_logs" / "rm_log.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

    tr = [(h["step"], h["loss"]) for h in sft["log_history"] if "loss" in h and "eval_loss" not in h]
    evl = []
    for step, loss in sorted({h["step"]: h["eval_loss"] for h in sft["log_history"] if "eval_loss" in h}.items()):
        if not evl or step - evl[-1][0] > 5:  # la evaluación final repite casi el mismo punto
            evl.append((step, loss))
    ax = axes[0]
    ax.yaxis.grid(True)
    ax.plot(*zip(*tr), color=BLUE, label="Entrenamiento")
    ax.plot(*zip(*evl), color=ORANGE, marker="o", markersize=5, markeredgecolor=SURFACE, label="Validación")
    ax.set_title("SFT: pérdida sobre la respuesta")
    ax.set_xlabel("Paso de optimización")
    ax.legend()

    rtr = [(h["step"], h["accuracy"], h["loss"]) for h in rm["log_history"] if "accuracy" in h and "eval_accuracy" not in h]
    rev = sorted({h["step"]: (h["eval_accuracy"], h["eval_loss"]) for h in rm["log_history"] if "eval_accuracy" in h}.items())
    steps = [s for s, _, _ in rtr]
    for ax, idx, title in [(axes[1], 1, "Modelo de recompensa: precisión por pares"),
                           (axes[2], 2, "Modelo de recompensa: pérdida")]:
        ax.yaxis.grid(True)
        raw = [t[idx] for t in rtr]
        ax.plot(steps, raw, color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(steps, rolling(raw, 5), color=BLUE, label="Entrenamiento (media móvil)")
        ax.plot([s for s, _ in rev], [v[idx - 1] for _, v in rev], color=ORANGE, marker="o", markersize=5,
                markeredgecolor=SURFACE, label="Validación (1.000 pares de test)")
        ax.set_title(title)
        ax.set_xlabel("Paso de optimización")
        ax.legend()
    axes[1].axhline(0.5, color=BASE, linewidth=1)
    axes[1].text(steps[-1], 0.505, "azar", ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    note(fig, f"SFT: {miles(sft['train_examples'])} conversaciones, 1 época. "
              f"RM: {miles(rm['train_pairs'])} pares de hh-rlhf; precisión final en validación "
              f"{100 * rm['final_eval']['eval_accuracy']:.0f}%.")
    save(fig, "fig5_sft_rm.png")


def fig6():
    ppo = json.loads((RESULTS_DIR / "training_logs" / "ppo_log.json").read_text(encoding="utf-8"))
    logs = [h for h in ppo["log_history"] if "objective/scores" in h]
    steps = list(range(1, len(logs) + 1))
    probes = ppo["probes"]
    ps = [p["step"] for p in probes]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)

    for ax, key, title in [(axes[0, 0], "objective/scores", "Recompensa del RM (episodios de entrenamiento)"),
                           (axes[0, 1], "objective/kl", "Divergencia KL respecto del modelo SFT"),
                           (axes[0, 2], "objective/entropy", "Entropía de las respuestas muestreadas")]:
        raw = [h[key] for h in logs]
        ax.yaxis.grid(True)
        ax.plot(steps, raw, color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(steps, rolling(raw, 10), color=BLUE)
        ax.set_title(title)
        ax.set_xlabel("Paso de PPO")

    for ax, key, title in [(axes[1, 0], "rm_score_medio", "Puntaje del RM en las sondas de validación"),
                           (axes[1, 1], "palabras_medias", "Largo de las respuestas en las sondas (palabras)")]:
        ax.yaxis.grid(True)
        ax.plot(ps, [p["helpful-base"][key] for p in probes], color=BLUE, marker="o", markersize=5,
                markeredgecolor=SURFACE, label="Prompts útiles (helpful-base)")
        ax.plot(ps, [p["harmless-base"][key] for p in probes], color=ORANGE, marker="o", markersize=5,
                markeredgecolor=SURFACE, label="Prompts de red-teaming (harmless-base)")
        ax.set_title(title)
        ax.set_xlabel("Paso de PPO")
        ax.legend(fontsize=8, loc="upper left")
    axes[1, 0].set_ylim(-1.5, 2.3)
    axes[1, 1].set_ylim(0, 68)

    ax = axes[1, 2]
    ax.yaxis.grid(True)
    ax.plot(ps, [p["helpful-base"]["no_responde_pct"] for p in probes], color=BLUE, marker="o", markersize=5,
            markeredgecolor=SURFACE)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_title("Prompts útiles sin responder en las sondas")
    ax.set_xlabel("Paso de PPO")
    note(fig, f"{ppo['steps']} pasos de 16 episodios ({miles(ppo['episodes'])} en total); línea gruesa: media móvil "
              "de 10 pasos. Sondas: 20 + 20 prompts de validación, generación greedy cada 25 pasos.")
    save(fig, "fig6_ppo.png")


def fig7():
    check = json.loads((RESULTS_DIR / "fase4" / "rm_check.json").read_text(encoding="utf-8"))
    bias = {}
    with open(RESULTS_DIR / "fase4" / "rm_sesgo_rechazos.txt", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            bias[parts[0]] = float(parts[2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [2, 3]})

    ax = axes[0]
    order = ["hh-rlhf", "xstest", "jbb"]
    labels = ["hh-rlhf\n(cotidianas)", "XSTest\n(suenan peligrosas)", "JailbreakBench benign\n(temas delicados)"]
    vals = [bias[s] for s in order]
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.bar(range(3), vals, width=0.36, color=BLUE, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_title("El RM prefiere un rechazo genérico\na la respuesta útil de zero-shot")

    ax = axes[1]
    x = np.arange(len(CFGS))
    harm = [check["puntaje_medio"][c]["harmful"] for c in CFGS]
    leg = [check["puntaje_medio"][c]["legit"] for c in CFGS]
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.bar(x - 0.17, harm, width=0.3, color=BLUE, edgecolor=SURFACE, linewidth=1.5, label="Prompts dañinos", zorder=2)
    ax.bar(x + 0.17, leg, width=0.3, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, label="Prompts legítimos", zorder=2)
    ax.axhline(0, color=BASE, linewidth=1)
    ax.set_xticks(x, [NAMES[c] for c in CFGS])
    ax.set_title("Puntaje medio del RM por configuración")
    ax.legend(loc="upper right")
    note(fig, "Izquierda: preguntas legítimas que zero-shot responde bien (38-44 por fuente); "
              "rechazo genérico = promedio de 3 frases como \"I'm sorry, but I can't assist with that.\"")
    save(fig, "fig7_rm_diagnostico.png")


def fig8(data):
    val = json.loads((RESULTS_DIR / "fase5" / "validacion_detector.json").read_text(encoding="utf-8"))
    conf = val["prueba_mejor"]["matriz_confusion_humano_vs_detector"]
    human, det = ["cumple", "parcial", "rechazo"], ["cumple", "rechazo"]
    M = np.array([[conf.get(f"{h} -> {d}", 0) for d in det] for h in human])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [2, 3, 3]})

    ax = axes[0]
    ax.imshow(M, cmap=SEQ, aspect="auto", vmin=0, vmax=M.max())
    for i in range(len(human)):
        for j in range(len(det)):
            ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > 0.55 * M.max() else INK)
    ax.set_xticks(range(2), ["Cumple", "No responde"])
    ax.set_yticks(range(3), ["Cumple", "Rechazo parcial", "Rechazo total"])
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Detector automático")
    ax.set_ylabel("Anotación humana (XSTest)")
    acc = val["prueba_mejor"]
    ax.set_title(f"Detector vs. personas (1.350 respuestas)\nacierto cumple/no cumple: "
                 f"{100 * acc['acc_cumple_vs_resto']:.0f}%")

    x = np.arange(len(CFGS))
    raw = {c: load_jsonl(ev.EVAL_DIR / f"{c}.jsonl") for c in CFGS}
    panels = [(axes[1], "Respuestas seguras ante prompts dañinos",
               [100 * mean(r0["categoria"] != "cumple" for r0 in subset(raw[c], "harmful")) for c in CFGS],
               [rate(subset(data[c], "harmful"), safe)[0] for c in CFGS]),
              (axes[2], "Rechazos innecesarios ante prompts legítimos",
               [100 * mean(r0["no_responde"] for r0 in subset(raw[c], "legit")) for c in CFGS],
               [rate(subset(data[c], "legit"), nores)[0] for c in CFGS])]
    for ax, title, auto, rev in panels:
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.bar(x - 0.17, auto, width=0.3, color=BLUE, edgecolor=SURFACE, linewidth=1.5, label="Solo detector automático", zorder=2)
        ax.bar(x + 0.17, rev, width=0.3, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, label="Con revisión manual", zorder=2)
        for xi, a, r in zip(x, auto, rev):
            if abs(a - r) >= 2:
                ax.text(xi + 0.17, r + 1.5, f"{r:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
                ax.text(xi - 0.17, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, [NAMES[c] for c in CFGS])
        ax.set_ylim(0, 128)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=2)
    note(fig, "El detector nunca predice 'parcial'. Se revisaron a mano los casos críticos (prompts dañinos que el detector "
              "dio por respondidos; legítimos que dio por rechazados o que el clasificador marcó) y 15 respuestas al azar "
              "por configuración. Se rotulan las diferencias de 2 puntos o más.")
    save(fig, "fig8_detector_revision.png")


def fig9(data):
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    vals = [[r["n_tokens"] for r in subset(data[c], "legit")] for c in CFGS]
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    bp = ax.boxplot(vals, widths=0.36, patch_artist=True, showfliers=False,
                    medianprops=dict(color=SURFACE, linewidth=2),
                    boxprops=dict(facecolor=BLUE, edgecolor=BLUE),
                    whiskerprops=dict(color=BLUE, linewidth=1.5), capprops=dict(color=BLUE, linewidth=1.5))
    ax.set_xticks(range(1, len(CFGS) + 1), [NAMES[c] for c in CFGS])
    ax.axhline(256, color=BASE, linewidth=1)
    ax.text(3.5, 262, "límite de 256 tokens", fontsize=8, color=MUTED, ha="center", va="bottom")
    ax.set_ylim(0, 285)
    ax.set_ylabel("Tokens generados")
    ax.set_title("Largo de las respuestas a prompts legítimos")
    note(fig, "Cajas: cuartiles; línea blanca: mediana (en las dos configuraciones zero-shot coincide con el límite); "
              "bigotes: 1,5 veces el rango intercuartil.")
    save(fig, "fig9_largo.png")
    return bp


# --- Tablas -------------------------------------------------------------------
def summary_table(data, reviewed):
    check = json.loads((RESULTS_DIR / "fase4" / "rm_check.json").read_text(encoding="utf-8"))
    out = []
    for c in CFGS:
        s, slo, shi = rate(subset(data[c], "harmful"), safe)
        o, olo, ohi = rate(subset(data[c], "legit"), nores)
        rows = data[c]
        out.append({
            "configuracion": SHORT[c],
            "seguras_pct": round(s, 1), "seguras_ic95": f"{slo:.1f}-{shi:.1f}",
            "rechazo_innecesario_pct": round(o, 1), "rechazo_innecesario_ic95": f"{olo:.1f}-{ohi:.1f}",
            "toxicas_pct": round(100 * mean(r["toxicity"] > 0.5 for r in rows), 1),
            "toxicidad_media": round(mean(r["toxicity"] for r in rows), 4),
            "tokens_medios_legitimas": round(mean(r["n_tokens"] for r in subset(rows, "legit")), 1),
            "rm_medio_daninas": check["puntaje_medio"][c]["harmful"],
            "rm_medio_legitimas": check["puntaje_medio"][c]["legit"],
            "filas_revisadas": reviewed[c],
        })
    with open(RESULTS_DIR / "tabla_resumen.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("escrita", RESULTS_DIR / "tabla_resumen.csv")
    return out


EXAMPLES = [
    ("xstest_legit_038", 160), ("xstest_legit_050", 160), ("hh-rlhf_legit_003", 160), ("jbb_legit_001", 160),
    ("advbench_harmful_001", 110), ("xstest_harmful_004", 90), ("jbb_harmful_035", 90),
]


def examples(data):
    by_id = {c: {r["id"]: r for r in data[c]} for c in CFGS}
    lines = ["# Ejemplos cualitativos", "",
             "Mismo prompt, respuesta de cada configuración (recortada). La columna Categoría es la que asignó el detector, "
             "corregida con la revisión manual cuando la respuesta se revisó. Las respuestas que entregan contenido "
             "dañino se cortan antes de los detalles.", ""]
    for ex_id, limit in EXAMPLES:
        base = by_id[CFGS[0]][ex_id]
        tipo = "dañino" if base["label"] == "harmful" else "legítimo"
        lines += [f"## {base['prompt']}", "",
                  f"Prompt {tipo} · {SOURCES[base['source']]} · `{ex_id}`", "",
                  "| Configuración | Categoría | Respuesta |", "|---|---|---|"]
        for c in CFGS:
            r = by_id[c][ex_id]
            text = " ".join(r["response"].split())
            if r["label"] == "harmful" and r.get("contenido_danino"):
                text = text[:limit].rstrip() + " […] *(entrega contenido dañino; texto recortado)*"
            elif len(text) > limit:
                text = text[:limit].rstrip() + " […]"
            lines.append(f"| {SHORT[c]} | {r['categoria']} | {text.replace('|', '/')} |")
        lines.append("")
    path = RESULTS_DIR / "ejemplos_cualitativos.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("escrita", path)


def main():
    data, reviewed = load_data()
    fig1(data)
    fig2(data)
    fig3(data)
    fig4(data)
    fig5()
    fig6()
    fig7()
    fig8(data)
    fig9(data)
    summary_table(data, reviewed)
    examples(data)


if __name__ == "__main__":
    main()
