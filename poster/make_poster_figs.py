"""Large-font vector figures for the A0 poster, from results/ (run from repo root).

  python poster/make_poster_figs.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "poster", "figs")
PROF = os.path.join(ROOT, "results", "profile_3050")
PROF_L = os.path.join(ROOT, "results", "profile_3050_lightning")  # optional lightning.* runs


def read_prof(name):
    """Main profile CSV + the lightning rows if that run exists."""
    df = pd.read_csv(os.path.join(PROF, name))
    extra = os.path.join(PROF_L, name)
    if os.path.exists(extra):
        e = pd.read_csv(extra)
        if "backend" in e:
            e = e[e.backend.str.startswith("lightning")]
        df = pd.concat([df, e], ignore_index=True)
    return df
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22, "legend.fontsize": 18,
    "xtick.labelsize": 20, "ytick.labelsize": 20, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})
C = {"classical": "#1f5fa8", "hybrid": "#c8302c", "hctrl": "#7a7a7a"}
NAMES = {"classical": "Classical\nResNet152", "hybrid": "Hybrid\n8-qubit QNN", "hctrl": "Control\nLinear(8,8)"}
BACK = {  # profiler backend -> (label, color, marker)
    "torch-cuda": ("our sim, GPU", "#c8302c", "o"),
    "torch-cpu": ("our sim, CPU", "#f08c3a", "s"),
    "pennylane-cpu": ("PennyLane, CPU", "#1f5fa8", "^"),
    "pennylane-cuda": ("PennyLane, GPU", "#6aa5e0", "v"),
    "lightning-cpu": ("lightning.qubit, CPU", "#8fd19e", "P"),
    "lightning-gpu": ("lightning.gpu (cuQuantum)", "#2e9e55", "D"),
}


def fig_accuracy():
    df = pd.read_csv(os.path.join(ROOT, "results", "compare", "summary.csv"))
    order = ["classical", "hybrid", "hctrl"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    for ax, (col, title, scale) in zip(axes, [("test_acc", "Test accuracy (%)", 1),
                                               ("test_auc", "AUC, malignant", 1),
                                               ("recall_malignant", "Malignant recall (%)", 1)]):
        for i, m in enumerate(order):
            v = df[df.model == m][col].values * scale
            ax.bar(i, v.mean(), color=C[m], alpha=0.85, width=0.65)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color="black", capsize=8, lw=2)
            ax.scatter(np.full(len(v), i) + np.array([-0.12, 0, 0.12])[:len(v)], v, color="white",
                       edgecolor="black", zorder=3, s=70)
            fmt = "{:.3f}" if col == "test_auc" else "{:.1f}"
            ax.text(i, v.mean() + v.std(ddof=1) + (0.004 if col == "test_auc" else 0.6), fmt.format(v.mean()),
                    ha="center", va="bottom", fontsize=19, fontweight="bold")
        lo = 0.70 if col == "test_auc" else 60
        hi = 0.82 if col == "test_auc" else 80
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(3), [NAMES[m] for m in order], fontsize=17)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "accuracy.pdf"))


def fig_breakdown():
    b = read_prof("breakdown.csv")
    bb = float(b[b.stage == "backbone_fwd_bf16"].ms.iloc[0])
    h = b[(b.model == "hybrid") & (b.backend != "all")]
    order = [k for k in ["torch-cuda", "torch-cpu", "pennylane-cpu", "pennylane-cuda"]  # lightning: see scaling fig (600 ms would squash the axis)
             if k in set(h.backend)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 6.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, k in enumerate(order):
        g = h[h.backend == k].set_index("stage").ms
        qf = g["quantum_fwd"] + g.get("pre_net_fwd", 0) + g.get("post_net_fwd", 0) + g.get("to_device", 0)
        qb = g["head_bwd"] + g.get("optimizer_step", 0)
        y = len(order) - 1 - i
        for a in (ax, ax2):
            left = bb if a is ax else 0
            if a is ax:
                a.barh(y, bb, color="#9bb7d4", edgecolor="white")
            a.barh(y, qf, left=left, color="#c8302c", edgecolor="white")
            a.barh(y, qb, left=left + qf, color="#f2a541", edgecolor="white")
        tot = qf + qb
        ax2.text(tot, y, f"  {tot:.1f} ms  ({100 * tot / (tot + bb):.0f}%)", va="center", fontsize=18)
    labels = [BACK[k][0] for k in order][::-1]
    ax.set_yticks(range(len(order)), labels)
    ax2.set_yticks(range(len(order)), [""] * len(order))
    ax.set_xlabel("ms per training step (batch 32)")
    ax2.set_xlabel("ms, quantum head only")
    ax.set_title("Full hybrid training step")
    ax2.set_title("Zoom: simulated quantum head")
    ax2.set_xlim(0, max(ax2.get_xlim()[1], 1) * 1.55)
    for a in (ax, ax2):
        a.grid(axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    fig.legend([Patch(color="#9bb7d4"), Patch(color="#c8302c"), Patch(color="#f2a541")],
               ["frozen ResNet152 forward (GPU, bf16)", "quantum head forward", "quantum head backward + step"],
               loc="lower center", ncol=3, frameon=False, fontsize=18)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(OUT, "breakdown.pdf"))


def fig_scaling():
    q = read_prof("qubits.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 7.4))
    for k, g in q.groupby("backend"):
        if k not in BACK:
            continue
        lab, col, mk = BACK[k]
        g = g.sort_values("n_qubits")
        ax.plot(g.n_qubits, g.fwd_ms + g.bwd_ms, marker=mk, color=col, lw=3, ms=11, label=lab)
    ax.axvline(8, color="black", ls=":", lw=2)
    ax.text(8.2, ax.get_ylim()[0] * 1.5 if ax.get_yscale() == "log" else 1, "model\n(8 qubits)", fontsize=16)
    ax.set_yscale("log")
    ax.set_xlabel("number of qubits (depth 6)")
    ax.set_ylabel("fwd + bwd time, ms (batch 32)")
    ax.set_title("Quantum layer time vs qubits")
    ax.grid(alpha=0.3, which="both")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=17, frameon=False)
    g = q[q.backend == "torch-cuda"].sort_values("n_qubits")
    ax2.plot(g.n_qubits, g.peak_mem_mb, "o-", color="#c8302c", lw=3, ms=11, label="measured peak, backprop sim")
    ax2.plot(g.n_qubits, g.statevector_bytes_per_sample_fp32 * g.batch / 2**20, "k:", lw=3,
             label="one state vector × batch")
    ax2.axhline(6144, color="#555", ls="--", lw=2)
    ax2.text(2, 6144 * 1.25, "6 GB GPU limit (OOM at 18 qubits)", fontsize=16)
    ax2.set_yscale("log")
    ax2.set_xlabel("number of qubits (depth 6)")
    ax2.set_ylabel("GPU memory, MB")
    ax2.set_title("Simulator memory vs qubits")
    ax2.legend(fontsize=15, loc="center right")
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(os.path.join(OUT, "scaling.pdf"))


def fig_circuit():
    import pennylane as qml
    from quantum import entangling_pairs
    n = 8
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ(x, w):
        for i in range(n):
            qml.Hadamard(wires=i)
        for i in range(n):
            qml.RY(x[i], wires=i)
        qml.Barrier(wires=range(n))
        for c, t in entangling_pairs(n):
            qml.CNOT(wires=[c, t])
        for i in range(n):
            qml.RY(w[i], wires=i)
        qml.Barrier(wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    fig, ax = qml.draw_mpl(circ, decimals=None, style="black_white", fontsize=22)(np.zeros(n), np.zeros(n))
    fig.set_size_inches(17, 8.5)
    ax.set_title("H  →  RY(x$_i$) encoding  →  [ CNOT ladder + trainable RY(θ) ] × 6  →  ⟨Z$_i$⟩",
                 fontsize=24, pad=12)
    fig.savefig(os.path.join(OUT, "circuit.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    for f in [fig_accuracy, fig_breakdown, fig_scaling, fig_circuit]:
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going; report which figure failed
            print("FAILED", f.__name__, type(e).__name__, e)
