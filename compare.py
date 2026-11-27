"""Aggregate runs/*/result.json into comparison tables + figures.

  python compare.py --runs runs --out results/compare

Outputs: summary.csv (per run), summary_agg.csv (mean ± std per model),
comparison.md, curves.png, confusion.png, stats.txt (McNemar + bootstrap).
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

MODELS = {
    "classical": "Classical ResNet152 (linear head)",
    "hybrid": "Hybrid: ResNet152 + 8-qubit QNN head",
    "hctrl": "Control: same head, circuit -> Linear(8,8)+tanh",
}
COLORS = {"classical": "#1f77b4", "hybrid": "#d62728", "hctrl": "#7f7f7f"}


def load_runs(root):
    rows = []
    for rj in sorted(glob.glob(os.path.join(root, "*", "result.json"))):
        d = os.path.dirname(rj)
        name = os.path.basename(d)
        kind, seed = name.rsplit("_s", 1)
        if kind not in MODELS:
            continue
        r = json.load(open(rj))
        log = pd.read_csv(os.path.join(d, "train_log.csv"))
        t = r["test"]
        rows.append({
            "model": kind, "seed": int(seed), "dir": d,
            "test_acc": t["acc"], "test_bal_acc": t["balanced_acc"], "test_auc": t["auc_malignant"],
            "recall_malignant": t["recall_malignant"], "recall_benign": t["recall_benign"],
            "best_epoch": r["best_epoch"], "best_val_loss": r["best_val_loss"],
            "val_acc_at_best": float(log.loc[log.epoch == r["best_epoch"], "val_acc"].iloc[0]),
            "trainable_params": r["trainable_params"],
            "sec_per_epoch": float(log["epoch_sec"].iloc[1:].median()),
            "peak_mem_mb": float(log["peak_mem_mb"].max()),
        })
    return pd.DataFrame(rows)


def mcnemar(pred_a, pred_b, y):
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def bootstrap_diff(pred_a, pred_b, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    d = ((pred_b[idx] == y[idx]).mean(1) - (pred_a[idx] == y[idx]).mean(1)) * 100
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/compare")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_runs(args.runs)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    metrics = ["test_acc", "test_bal_acc", "test_auc", "recall_malignant", "recall_benign",
               "val_acc_at_best", "best_epoch", "sec_per_epoch", "peak_mem_mb", "trainable_params"]
    agg = df.groupby("model")[metrics].agg(["mean", "std"])
    agg = agg.reindex([m for m in MODELS if m in agg.index])
    agg.to_csv(os.path.join(args.out, "summary_agg.csv"))

    # ---- paired statistics on the test set, same seed (same backbone) ----
    # (a, b): CI is for acc(b) - acc(a). hctrl vs hybrid is the actual "does the
    # circuit help?" question: identical features, identical head size.
    stats = []
    for a, b in [("classical", "hybrid"), ("classical", "hctrl"), ("hctrl", "hybrid")]:
        for s in sorted(df.seed.unique()):
            pa = os.path.join(args.runs, f"{a}_s{s}", "test_predictions.csv")
            pb = os.path.join(args.runs, f"{b}_s{s}", "test_predictions.csv")
            if not (os.path.exists(pa) and os.path.exists(pb)):
                continue
            A, B = pd.read_csv(pa), pd.read_csv(pb)
            y = A.label.values
            n01, n10, p = mcnemar(A.pred.values, B.pred.values, y)
            lo, hi = bootstrap_diff(A.pred.values, B.pred.values, y)
            stats.append(f"seed {s} {b} vs {a}: only-{a}-correct={n01}, only-{b}-correct={n10}, "
                         f"McNemar exact p={p:.3f}, acc({b})-acc({a}) 95% bootstrap CI [{lo:+.1f}, {hi:+.1f}] pp")
    stats.append(f"({len(stats)} paired tests; Bonferroni threshold for alpha=0.05 is p<{0.05/max(len(stats),1):.4f})")
    with open(os.path.join(args.out, "stats.txt"), "w") as f:
        f.write("\n".join(stats) + "\n")

    # ---- markdown table ----
    def ms(m, k, fmt="{:.1f}"):
        if m not in agg.index:
            return "-"
        mu, sd = agg.loc[m, (k, "mean")], agg.loc[m, (k, "std")]
        return (fmt + " ± " + fmt).format(mu, 0 if np.isnan(sd) else sd)

    n_seeds = df.groupby("model").seed.nunique().to_dict()
    lines = ["| Model | seeds | Test acc % | Balanced acc % | AUC (malignant) | Recall malignant % | Recall benign % | Trainable params | wall s/epoch* | Peak GPU MB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m in agg.index:
        lines.append(f"| {MODELS[m]} | {n_seeds[m]} | {ms(m,'test_acc')} | {ms(m,'test_bal_acc')} | {ms(m,'test_auc','{:.3f}')} | "
                     f"{ms(m,'recall_malignant')} | {ms(m,'recall_benign')} | {int(agg.loc[m, ('trainable_params','mean')]):,} | "
                     f"{ms(m,'sec_per_epoch')} | {agg.loc[m, ('peak_mem_mb','mean')]:.0f} |")
    md = "\n".join(lines) + "\n\nTest set: official CBIS-DDSM Mass test split (378 ROI crops, 147 malignant, 201 patients).\n"
    md += "Mean ± std over seeds; checkpoint = lowest val loss (patient-grouped val split).\n"
    md += ("*wall s/epoch (train+val) is measured while other runs shared the GPU (run_all.sh overlaps "
           "jobs), so it is only indicative; use profile_hybrid.py for clean timing.\n\n```\n") + "\n".join(stats) + "\n```\n"
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write(md)
    print(md)

    # ---- curves (mean over seeds) ----
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for m in agg.index:
        logs = [pd.read_csv(os.path.join(d, "train_log.csv")) for d in df[df.model == m].dir]
        L = min(len(l) for l in logs)
        for col, ax, ls in [("train_loss", axes[0], "-"), ("val_loss", axes[0], "--"),
                            ("val_acc", axes[1], "--"), ("val_auc", axes[2], "--")]:
            arr = np.stack([l[col].values[:L] for l in logs])
            ep = np.arange(L)
            lab = f"{m} {col.split('_')[0]}"
            ax.plot(ep, arr.mean(0), ls, color=COLORS[m], label=lab)
            ax.fill_between(ep, arr.min(0), arr.max(0), color=COLORS[m], alpha=0.12)
    for ax, t in zip(axes, ["Loss (solid=train, dashed=val)", "Val accuracy %", "Val AUC (malignant)"]):
        ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "curves.png"), dpi=200)

    # ---- confusion matrices (summed over seeds) ----
    fig, axes = plt.subplots(1, len(agg.index), figsize=(4.2 * len(agg.index), 3.8))
    for ax, m in zip(np.atleast_1d(axes), agg.index):
        cm = sum(np.array(json.load(open(os.path.join(d, "result.json")))["test"]["confusion"]) for d in df[df.model == m].dir)
        cm = cm / len(df[df.model == m])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_xticks([0, 1], ["Malignant", "Benign"]); ax.set_yticks([0, 1], ["Malignant", "Benign"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{m} (mean over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confusion.png"), dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
