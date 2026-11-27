"""Dataset-free forward/backward profiling of the hybrid CNN-QNN (random inputs).

Experiments (--exp, comma-separated; default all):
  breakdown : one training step split into stages (backbone fwd, pre-net, quantum
              fwd, post-net, loss, backward of the trainable head), for each
              quantum backend; plus the classical ResNet152 fine-tuning step.
  qubits    : quantum layer fwd/bwd time + memory vs number of qubits.
  depth     : quantum layer fwd/bwd time vs circuit depth.

Backends: torch-cuda (our GPU state-vector sim), torch-cpu (same code on CPU),
pennylane (default.qubit, CPU, backprop — the original implementation).

  python profile_hybrid.py --iters 2 --warmup 1 --max-qubits 8 --max-depth 3 --out smoke
  nohup python profile_hybrid.py --out results/profile_3050 > results/profile.log 2>&1 &
"""
import argparse
import os
import platform
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from common import ClassicalResNet, DressedHead
from quantum import TorchStatevectorQNN, make_pennylane_layer

CUDA = torch.cuda.is_available()


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, dev, iters, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        sync(dev)
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


DEFAULT_BACKENDS = "torch-cuda,torch-cpu,pennylane-cpu,pennylane-cuda"
SELECTED = DEFAULT_BACKENDS.split(",")


def backends():
    # (name, quantum kind, device the layer's *inputs* live on). The lightning
    # devices take host tensors (CPUQuantumLayer), so their activations live on CPU.
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    out = [("torch-cuda", "torch", gpu), ("torch-cpu", "torch", cpu),
           ("pennylane-cpu", "pennylane", cpu), ("pennylane-cuda", "pennylane-gpu", gpu),
           ("lightning-cpu", "lightning", cpu), ("lightning-gpu", "lightning-gpu", cpu)]
    return [b for b in out if b[0] in SELECTED and (CUDA or b[2].type == "cpu")
            and (CUDA or b[0] != "lightning-gpu")]


# --------------------------------------------------------------------------- #
def exp_breakdown(args):
    rows = []
    B = args.batch
    gdev = torch.device("cuda" if CUDA else "cpu")
    ce = nn.CrossEntropyLoss()

    # Backbone forward (frozen, as in hybrid training) — shared by all backends.
    base = ClassicalResNet(pretrained=False).to(gdev).eval().to(memory_format=torch.channels_last)
    x = torch.randn(B, 3, 224, 224, device=gdev).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 2, (B,), device=gdev)
    for amp in [False, True] if CUDA else [False]:
        def fe():
            with torch.no_grad(), torch.autocast(gdev.type, dtype=torch.bfloat16, enabled=amp):
                return torch.flatten(base.feature_extractor(x), 1)
        t = timeit(fe, gdev, args.iters, args.warmup)
        rows.append(dict(model="hybrid", backend="all", stage=f"backbone_fwd{'_bf16' if amp else '_fp32'}",
                         device=gdev.type, ms=t))
    feats_g = fe().float()

    for name, kind, dev in backends():
        head = DressedHead(kind, args.n_qubits, args.q_depth).to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        f = feats_g.to(dev)
        yy = y.to(dev)
        h2d = timeit(lambda: feats_g.to(dev), dev, args.iters, args.warmup) if dev != gdev else 0.0

        def pre():
            return torch.tanh(head.pre_net(f)) * (torch.pi / 2)
        a = pre()

        def q():
            return head.q_layer(a)
        qa = q().float()

        stage = {"to_device": h2d,
                 "pre_net_fwd": timeit(pre, dev, args.iters, args.warmup),
                 "quantum_fwd": timeit(q, dev, args.iters, args.warmup),
                 "post_net_fwd": timeit(lambda: head.post_net(qa), dev, args.iters, args.warmup)}

        # backward of the whole head (dominated by the quantum layer), measured separately
        def fwd_loss():
            return ce(head(f), yy)

        def bwd():
            opt.zero_grad(set_to_none=True)
            loss = fwd_loss()
            sync(dev)
            t0 = time.perf_counter()
            loss.backward()
            sync(dev)
            bwd.t.append((time.perf_counter() - t0) * 1e3)
        bwd.t = []
        timeit(bwd, dev, args.iters, args.warmup)
        stage["head_bwd"] = statistics.median(bwd.t[args.warmup:])
        stage["optimizer_step"] = timeit(opt.step, dev, args.iters, args.warmup)

        # isolate quantum-only backward
        aq = a.detach().requires_grad_(True)

        def qb():
            out = head.q_layer(aq)
            sync(dev)
            t0 = time.perf_counter()
            out.sum().backward()
            sync(dev)
            qb.t.append((time.perf_counter() - t0) * 1e3)
        qb.t = []
        timeit(qb, dev, args.iters, args.warmup)
        stage["quantum_bwd"] = statistics.median(qb.t[args.warmup:])
        for k, v in stage.items():
            rows.append(dict(model="hybrid", backend=name, stage=k, device=dev.type, ms=v))
        print(name, {k: round(v, 3) for k, v in stage.items()}, flush=True)
        del head

    # Classical fine-tuning step for reference (layer3+layer4+fc trainable).
    del base
    torch.cuda.empty_cache() if CUDA else None
    cls = ClassicalResNet(pretrained=False).to(gdev).train().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in cls.parameters() if p.requires_grad], lr=1e-5)
    for amp in [False, True] if CUDA else [False]:
        fw, bw = [], []

        def step():
            opt.zero_grad(set_to_none=True)
            sync(gdev); t0 = time.perf_counter()
            with torch.autocast(gdev.type, dtype=torch.bfloat16, enabled=amp):
                out = cls(x)
            loss = ce(out.float(), y)
            sync(gdev); t1 = time.perf_counter()
            loss.backward()
            sync(gdev); t2 = time.perf_counter()
            opt.step()
            fw.append((t1 - t0) * 1e3); bw.append((t2 - t1) * 1e3)
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        timeit(step, gdev, args.iters, args.warmup)
        mem = torch.cuda.max_memory_allocated() / 2**20 if CUDA else 0
        tag = "_bf16" if amp else "_fp32"
        rows.append(dict(model="classical", backend="-", stage="full_fwd" + tag, device=gdev.type,
                         ms=statistics.median(fw[args.warmup:])))
        rows.append(dict(model="classical", backend="-", stage="full_bwd" + tag, device=gdev.type,
                         ms=statistics.median(bw[args.warmup:]), peak_mem_mb=mem))
    df = pd.DataFrame(rows)
    df["batch"] = B
    return df


# --------------------------------------------------------------------------- #
def q_fwd_bwd(kind, dev, n, depth, B, iters, warmup):
    if kind == "torch":
        layer = TorchStatevectorQNN(n, depth)
    elif kind == "pennylane-gpu":
        layer = make_pennylane_layer(n, depth, start_state_device=dev)
    elif kind == "lightning":
        layer = make_pennylane_layer(n, depth, "lightning.qubit")
    elif kind == "lightning-gpu":
        layer = make_pennylane_layer(n, depth, "lightning.gpu")
    else:
        layer = make_pennylane_layer(n, depth)
    layer = layer.to(dev)
    x = (torch.rand(B, n, device=dev) * 3.14 - 1.57)
    if kind == "pennylane":
        x = x.double()
    x.requires_grad_(True)
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
    fwd = timeit(lambda: layer(x), dev, iters, warmup)
    bt = []

    def fb():
        out = layer(x)
        sync(dev); t0 = time.perf_counter()
        out.sum().backward()
        sync(dev); bt.append((time.perf_counter() - t0) * 1e3)
    timeit(fb, dev, iters, warmup)
    mem = (torch.cuda.max_memory_allocated() - m0) / 2**20 if dev.type == "cuda" else float("nan")
    return fwd, statistics.median(bt[warmup:]), mem


def gate_counts(n, depth):
    return {"gates_1q": n * (2 + depth), "gates_cnot": (n - 1) * depth,
            "statevector_bytes_per_sample_fp32": 4 * 2**n}


def exp_scaling(args, which):
    rows = []
    if which == "qubits":
        grid = [(n, args.q_depth) for n in range(2, args.max_qubits + 1, 2)]
    else:
        grid = [(args.n_qubits, d) for d in [1, 2, 3, 4, 6, 8, 12, 16, 24] if d <= args.max_depth]
    for name, kind, dev in backends():
        for n, d in grid:
            if kind.startswith(("pennylane", "lightning")) and n > args.max_pl_qubits:
                continue
            if dev.type == "cpu" and kind == "torch" and n > args.max_cpu_qubits:
                continue
            try:
                f, b, m = q_fwd_bwd(kind, dev, n, d, args.batch, args.iters, args.warmup)
            except torch.cuda.OutOfMemoryError:
                print(f"OOM {name} n={n} d={d}"); torch.cuda.empty_cache(); break
            rows.append(dict(backend=name, n_qubits=n, depth=d, batch=args.batch, fwd_ms=f, bwd_ms=b,
                             peak_mem_mb=m, **gate_counts(n, d)))
            print(which, name, n, d, f"fwd {f:.2f} bwd {b:.2f} ms mem {m:.1f}MB", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def plot_breakdown(df, out):
    h = df[(df.model == "hybrid") & (df.backend != "all")]
    piv = h.pivot_table(index="backend", columns="stage", values="ms")
    order = ["to_device", "pre_net_fwd", "quantum_fwd", "post_net_fwd", "quantum_bwd", "head_bwd", "optimizer_step"]
    piv = piv[[c for c in order if c in piv.columns]]
    bb = df[(df.backend == "all") & (df.stage == "backbone_fwd_bf16")].ms
    bb = float(bb.iloc[0]) if len(bb) else float(df[df.stage == "backbone_fwd_fp32"].ms.iloc[0])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    head = piv.drop(columns=["quantum_bwd"], errors="ignore").copy()  # head_bwd already contains it
    plot = head.copy()
    plot.insert(0, "backbone_fwd (frozen, bf16)", bb)
    colors = dict(zip(plot.columns, plt.cm.tab10.colors))
    plot.plot.barh(stacked=True, ax=ax, color=[colors[c] for c in plot.columns], legend=False)
    for i, tot in enumerate(plot.sum(axis=1)):
        ax.text(tot, i, f" {tot:.1f}", va="center", fontsize=8)
    ax.set_xlabel(f"ms per training step (batch {df.batch.iloc[0]})")
    ax.set_title("Full hybrid training step"); ax.grid(alpha=0.3, axis="x"); ax.set_ylabel("")
    head.plot.barh(stacked=True, ax=ax2, color=[colors[c] for c in head.columns], legend=False)
    for i, tot in enumerate(head.sum(axis=1)):
        ax2.text(tot, i, f" {tot:.1f} ms ({100 * tot / (tot + bb):.0f}% of step)", va="center", fontsize=8)
    ax2.set_xlim(0, head.sum(axis=1).max() * 1.6)
    ax2.set_xlabel("ms (zoom: quantum head only)"); ax2.set_title("Quantum head, fwd + bwd"); ax2.set_ylabel("")
    ax2.grid(alpha=0.3, axis="x"); ax2.set_yticklabels([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in plot.columns]
    fig.legend(handles, plot.columns, loc="lower center", ncol=len(plot.columns), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "breakdown.png"), dpi=200)


def plot_scaling(df, x, out, fname):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in df.groupby("backend"):
        axes[0].plot(g[x], g.fwd_ms, "o-", label=f"{name} fwd")
        axes[0].plot(g[x], g.bwd_ms, "s--", label=f"{name} bwd")
    axes[0].set_yscale("log"); axes[0].set_xlabel(x); axes[0].set_ylabel(f"ms (batch {df.batch.iloc[0]})")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3); axes[0].set_title(f"Quantum layer time vs {x}")
    g = df[df.backend == "torch-cuda"]
    if len(g):
        axes[1].plot(g[x], g.peak_mem_mb, "o-", label="measured peak (fwd+bwd, torch-cuda)")
        axes[1].plot(g[x], g.statevector_bytes_per_sample_fp32 * g.batch / 2**20, "k:", label="one statevector x batch")
        axes[1].set_yscale("log"); axes[1].set_xlabel(x); axes[1].set_ylabel("MB")
        axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3); axes[1].set_title("GPU memory")
    fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="breakdown,qubits,depth")
    ap.add_argument("--backends", default=DEFAULT_BACKENDS,
                    help="comma list of: torch-cuda,torch-cpu,pennylane-cpu,pennylane-cuda,lightning-cpu,lightning-gpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-qubits", type=int, default=8)
    ap.add_argument("--q-depth", type=int, default=6)
    ap.add_argument("--max-qubits", type=int, default=22)
    ap.add_argument("--max-pl-qubits", type=int, default=14)
    ap.add_argument("--max-cpu-qubits", type=int, default=16, help="18q w/ autograd needs ~7 GB RAM")
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for torch (shared machine)")
    ap.add_argument("--out", default="results/profile")
    args = ap.parse_args()
    SELECTED[:] = args.backends.split(",")
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = True

    import pennylane
    with open(os.path.join(args.out, "env.txt"), "w") as f:
        f.write(f"python {platform.python_version()}\ntorch {torch.__version__}\npennylane {pennylane.__version__}\n"
                f"gpu {torch.cuda.get_device_name() if CUDA else 'none'}\ncpu {platform.processor()} threads={args.threads}\n"
                f"args {vars(args)}\n")

    exps = args.exp.split(",")
    if "breakdown" in exps:
        df = exp_breakdown(args)
        df.to_csv(os.path.join(args.out, "breakdown.csv"), index=False)
        plot_breakdown(df, args.out)
    if "qubits" in exps:
        df = exp_scaling(args, "qubits")
        df.to_csv(os.path.join(args.out, "qubits.csv"), index=False)
        plot_scaling(df, "n_qubits", args.out, "qubits.png")
    if "depth" in exps:
        df = exp_scaling(args, "depth")
        df.to_csv(os.path.join(args.out, "depth.csv"), index=False)
        plot_scaling(df, "depth", args.out, "depth.png")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
