"""Train + test-evaluate the classical baseline or the hybrid CNN-QNN model.

Replaces resenet152.py, qnn.py, classical_inference.py and qnn_inference.py.

  # 1) classical ResNet152 baseline (fine-tunes layer3, layer4, head)
  python train.py --model classical --out runs/classical_s42
  # 2) hybrid: frozen backbone from (1) + 8-qubit dressed quantum head (GPU sim)
  python train.py --model hybrid --backbone runs/classical_s42/best.pth --out runs/hybrid_s42
  # 3) ablation: same head, circuit replaced by classical Linear(8,8)+tanh
  python train.py --model hybrid --middle classical --backbone runs/classical_s42/best.pth --out runs/hctrl_s42

Fixes vs the original scripts
  * train/val split grouped by patient_id (the old row split leaked CC/MLO views
    of the same lesion into val); the official CBIS-DDSM test set is untouched.
  * best checkpoint chosen by lowest val loss, then evaluated ONCE on test.
  * non-interactive (argparse), seeded, DataLoader workers + pinned memory,
    bf16 autocast for the CNN on GPU, quantum layer simulated on GPU in fp32.
  * per-epoch timing and peak-GPU-memory logging; test metrics + predictions saved.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import (
    CLASS_NAMES,
    ClassicalResNet,
    HybridModel,
    MammoDataset,
    patient_split,
    seed_everything,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["classical", "hybrid"], required=True)
    ap.add_argument("--middle", default="torch", choices=["torch", "pennylane", "pennylane-gpu", "lightning", "lightning-gpu", "classical"],
                    help="hybrid only: quantum backend, or 'classical' for the ablation control")
    ap.add_argument("--backbone", help="hybrid only: classical checkpoint to take the feature extractor from")
    ap.add_argument("--n-qubits", type=int, default=8)
    ap.add_argument("--q-depth", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=0, help="early stop after N epochs w/o val-loss improvement (0=off)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=None, help="default 1e-3 classical, 2e-3 hybrid")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42, help="patient-level train/val split seed")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/val/test images")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def make_loaders(args):
    train_full = pd.read_csv(os.path.join(args.data, "train_index.csv"))
    test_df = pd.read_csv(os.path.join(args.data, "test_index.csv"))
    train_df, val_df = patient_split(train_full, 0.2, args.split_seed)
    if args.limit:
        train_df, val_df, test_df = (d.sample(min(args.limit, len(d)), random_state=0) for d in (train_df, val_df, test_df))

    counts = train_df["pathology"].value_counts().sort_index().values
    sample_w = train_df["pathology"].map(dict(enumerate(1.0 / counts))).values
    g = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True, generator=g)

    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True,
              persistent_workers=args.workers > 0)
    loaders = {
        "train": DataLoader(MammoDataset(train_df, True), sampler=sampler, **kw),
        "val": DataLoader(MammoDataset(val_df, False), shuffle=False, **kw),
        "test": DataLoader(MammoDataset(test_df, False), shuffle=False, **kw),
    }
    sizes = {k: len(v) for k, v in [("train", train_df), ("val", val_df), ("test", test_df)]}
    pats = {k: v.patient_id.nunique() for k, v in [("train", train_df), ("val", val_df), ("test", test_df)]}
    return loaders, sizes, pats


def build_model(args, device):
    if args.model == "classical":
        model = ClassicalResNet(unfreeze_from="layer3").to(device)
        lr_head = args.lr_head or 1e-3
        opt = optim.AdamW(
            [{"params": model.trainable_backbone_params(), "lr": args.lr_backbone},
             {"params": model.classifier.parameters(), "lr": lr_head}],
            weight_decay=1e-4,
        )
    else:
        assert args.backbone, "--backbone is required for --model hybrid"
        base = ClassicalResNet(pretrained=False)
        base.load_state_dict(torch.load(args.backbone, map_location="cpu"))
        model = HybridModel(base.feature_extractor, args.middle, args.n_qubits, args.q_depth).to(device)
        lr_head = args.lr_head or 2e-3
        opt = optim.Adam(model.head.parameters(), lr=lr_head)
    return model, opt


def run_epoch(model, loader, device, criterion, amp, optimizer=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, n = 0.0, 0
    ys, probs = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            tot_loss += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu())
            probs.append(torch.softmax(logits.float(), 1).detach().cpu())
    y = torch.cat(ys).numpy()
    p = torch.cat(probs).numpy()
    return tot_loss / n, y, p


def metrics(y, p):
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    rec = cm.diagonal() / cm.sum(1).clip(min=1)
    return {
        "acc": 100 * accuracy_score(y, pred),
        "balanced_acc": 100 * balanced_accuracy_score(y, pred),
        # AUC with malignant (label 0) as the positive class
        "auc_malignant": float(roc_auc_score(y == 0, p[:, 0])) if len(set(y)) == 2 else float("nan"),
        "recall_malignant": 100 * rec[0],
        "recall_benign": 100 * rec[1],
        "confusion": cm.tolist(),
    }


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    loaders, sizes, pats = make_loaders(args)
    model, opt = build_model(args, device)
    model = model.to(memory_format=torch.channels_last)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"args": vars(args), "sizes": sizes, "patients": pats, "trainable_params": n_train,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "torch": torch.__version__}
    print(json.dumps(info, indent=1))

    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                                "val_auc", "lr", "epoch_sec", "peak_mem_mb"])

    best_loss, best_epoch, bad = float("inf"), -1, 0
    t_start = time.time()
    for epoch in range(args.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tr_loss, ty, tp = run_epoch(model, loaders["train"], device, criterion, amp, opt)
        va_loss, vy, vp = run_epoch(model, loaders["val"], device, criterion, amp)
        dt = time.time() - t0
        sched.step(va_loss)
        vm = metrics(vy, vp)
        tr_acc = 100 * (tp.argmax(1) == ty).mean()
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
        lr = opt.param_groups[-1]["lr"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, tr_loss, tr_acc, va_loss, vm["acc"], vm["auc_malignant"], lr, dt, mem])
        flag = ""
        if va_loss < best_loss:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
            flag = "  *best"
        else:
            bad += 1
        print(f"ep {epoch:3d} | train {tr_loss:.4f} {tr_acc:5.1f}% | val {va_loss:.4f} {vm['acc']:5.1f}% "
              f"auc {vm['auc_malignant']:.3f} | lr {lr:.1e} | {dt:5.1f}s {mem:6.0f}MB{flag}", flush=True)
        if args.patience and bad >= args.patience:
            print(f"early stop: no val-loss improvement for {args.patience} epochs")
            break
    train_sec = time.time() - t_start

    # ---- final, single evaluation on the held-out official test set ----
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pth"), map_location=device))
    te_loss, y, p = run_epoch(model, loaders["test"], device, criterion, amp)
    tm = metrics(y, p)
    tm["loss"] = te_loss
    pd.DataFrame({"label": y, "p_malignant": p[:, 0], "pred": p.argmax(1)}).to_csv(
        os.path.join(args.out, "test_predictions.csv"), index=False)
    result = {**info, "best_epoch": best_epoch, "best_val_loss": best_loss,
              "train_sec": train_sec, "epochs_run": epoch + 1, "test": tm}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("\nTEST (best-val-loss checkpoint, epoch %d)" % best_epoch)
    print(classification_report(y, p.argmax(1), labels=[0, 1], target_names=CLASS_NAMES, digits=3, zero_division=0))
    print({k: v for k, v in tm.items()})


if __name__ == "__main__":
    main()
