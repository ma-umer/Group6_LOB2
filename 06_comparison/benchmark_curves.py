"""
Threshold-free comparison of the two final models on the benchmark set:
ROC and precision-recall curves of the von Heijne score and the SVM decision
value, with the area under each curve and a bootstrap 95 % confidence interval.

Nothing is retrained: the script reads the per-protein scores that
compare_models.py writes to comparison_results/benchmark_predictions.tsv.
The dot on each curve is the model's actual operating point (von Heijne
threshold fixed on validation fold 5; SVM decision value 0).

Outputs (comparison_results/):
  benchmark_roc_pr.png   ROC | precision-recall, both models
  benchmark_roc_pr.tsv   AUROC and average precision with 95 % CI, the
                         operating points, and the SVM - von Heijne differences

    python 06_comparison/benchmark_curves.py        # a few seconds; after compare_models.py
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
VH_DIR = PROJECT_DIR / "04_von_heijne"
CMP_DIR = BASE_DIR / "comparison_results"

N_BOOT = 2000   # same bootstrap as compare_models.py
SEED = 42


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vh = load_module("vh_model", VH_DIR / "von_heijne_method.py")   # also sets the shared figure style
SERIES, INK, INK_2, MUTED = vh.SERIES, vh.INK, vh.INK_2, vh.MUTED
MODELS = {  # name: (score column, call column, colour) - colours as in compare_models.py
    "von Heijne": ("vh_score", "vh_pred", SERIES[0]),
    "SVM": ("svm_score", "svm_pred", SERIES[1]),
}


def stratified_bootstrap(y, scores, n=N_BOOT, seed=SEED):
    """AUROC and AP of every model on the same stratified resamples, so the
    differences between models are paired."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {m: {"AUROC": [], "AP": []} for m in scores}
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for m, s in scores.items():
            out[m]["AUROC"].append(roc_auc_score(y[idx], s[idx]))
            out[m]["AP"].append(average_precision_score(y[idx], s[idx]))
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


def main():
    bench = pd.read_csv(CMP_DIR / "benchmark_predictions.tsv", sep="\t")
    y = bench["Class"].to_numpy().astype(int)
    scores = {m: bench[s].to_numpy(float) for m, (s, _, _) in MODELS.items()}
    calls = {m: bench[c].to_numpy().astype(int) for m, (_, c, _) in MODELS.items()}
    theta = float(pd.read_csv(VH_DIR / "model_results" / "final_model.tsv", sep="\t",
                              index_col="Parameter").loc["threshold", "Value"])
    cut = {"von Heijne": theta, "SVM": 0.0}

    boot = stratified_bootstrap(y, scores)
    rows = []
    for m in MODELS:
        p = calls[m]
        tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
        rows.append({
            "Model": m,
            "AUROC": roc_auc_score(y, scores[m]),
            "AUROC 95% CI low": np.percentile(boot[m]["AUROC"], 2.5),
            "AUROC 95% CI high": np.percentile(boot[m]["AUROC"], 97.5),
            "AP": average_precision_score(y, scores[m]),
            "AP 95% CI low": np.percentile(boot[m]["AP"], 2.5),
            "AP 95% CI high": np.percentile(boot[m]["AP"], 97.5),
            "Operating threshold": cut[m],
            "Operating recall (TPR)": tp / (y == 1).sum(),
            "Operating FPR": fp / (y == 0).sum(),
            "Operating precision": tp / max(tp + fp, 1),
        })
    for metric in ("AUROC", "AP"):
        d = boot["SVM"][metric] - boot["von Heijne"][metric]
        rows.append({
            "Model": f"Difference SVM - von Heijne ({metric})",
            metric: rows[1][metric] - rows[0][metric],
            f"{metric} 95% CI low": np.percentile(d, 2.5),
            f"{metric} 95% CI high": np.percentile(d, 97.5),
        })
    table = pd.DataFrame(rows)
    table.to_csv(CMP_DIR / "benchmark_roc_pr.tsv", sep="\t", index=False)

    # ---- figure -------------------------------------------------------------
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for i, (m, (_, _, col)) in enumerate(MODELS.items()):
        r = rows[i]
        fpr, tpr, _ = roc_curve(y, scores[m])
        ax_roc.plot(fpr, tpr, color=col, lw=2,
                    label=f"{m}  AUC {r['AUROC']:.3f} [{r['AUROC 95% CI low']:.3f}–{r['AUROC 95% CI high']:.3f}]")
        ax_roc.scatter(r["Operating FPR"], r["Operating recall (TPR)"], color=col, s=70,
                       edgecolor="white", linewidth=1.5, zorder=5)
        prec, rec, _ = precision_recall_curve(y, scores[m])
        ax_pr.plot(rec, prec, color=col, lw=2,
                   label=f"{m}  AP {r['AP']:.3f} [{r['AP 95% CI low']:.3f}–{r['AP 95% CI high']:.3f}]")
        ax_pr.scatter(r["Operating recall (TPR)"], r["Operating precision"], color=col, s=70,
                      edgecolor="white", linewidth=1.5, zorder=5)

    ax_roc.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Random")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
               title="ROC curve, benchmark", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    ax_roc.legend(loc="lower right", fontsize=9.5)
    ax_roc.grid(True)
    # inset: the low-FPR region, where the operating points lie
    ins = ax_roc.inset_axes([0.57, 0.27, 0.40, 0.26])   # kept below the diagonal
    for i, (m, (_, _, col)) in enumerate(MODELS.items()):
        fpr, tpr, _ = roc_curve(y, scores[m])
        ins.plot(fpr, tpr, color=col, lw=1.6)
        ins.scatter(rows[i]["Operating FPR"], rows[i]["Operating recall (TPR)"], color=col, s=40,
                    edgecolor="white", linewidth=1, zorder=5)
    ins.set_xlim(0, 0.10)
    ins.set_ylim(0.5, 1.0)
    ins.tick_params(labelsize=8)
    ins.set_xlabel("zoom: FPR 0–10 %", fontsize=8.5, color=INK_2, labelpad=2)
    ins.grid(True)

    base = y.mean()
    ax_pr.axhline(base, ls="--", color=MUTED, lw=1, label=f"Random ({base:.2f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve, benchmark",
              xlim=(-0.01, 1.01), ylim=(0, 1.02))
    ax_pr.legend(loc="lower left", bbox_to_anchor=(0, 0.14), fontsize=9.5)
    ax_pr.grid(True)
    fig.text(0.5, -0.02, f"{int(y.sum())} positives / {int((y == 0).sum())} negatives. Dots = operating "
             f"point of each final model (von Heijne θ = {theta:.2f}; SVM decision value 0). "
             f"95 % CI: stratified bootstrap, {N_BOOT} resamples.",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout()
    out = CMP_DIR / "benchmark_roc_pr.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
    print("wrote", out.relative_to(PROJECT_DIR), "and benchmark_roc_pr.tsv")


if __name__ == "__main__":
    main()
