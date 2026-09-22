"""Measure real training throughput, so the epoch estimate is observed not derived.

Two first-principles estimates for this run have already been wrong -- one that
ignored the 22.7 GB RAM requirement entirely. This drives the actual DataLoader,
model, loss and optimizer for a fixed number of steps and extrapolates from what
the hardware does.

Reports steady-state rate separately from the first steps, because early batches
pay page-cache misses that later ones do not.
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import psutil
import torch

from branch_c.config import load_config
from branch_c.cli import prepare_lazy_multi_timeframe_datasets
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.dataset import create_dataloaders


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--feature-cache", default="cache/features")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit-stocks", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.batch_size:
        cfg.training.batch_size = args.batch_size

    proc = psutil.Process()
    t0 = time.time()
    train_ds, val_ds, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, limit_stocks=args.limit_stocks, feature_cache=args.feature_cache)
    setup_s = time.time() - t0

    print(f"dataset setup      : {setup_s/60:.1f} min")
    print(f"train / val / test : {len(train_ds):,} / {len(val_ds):,} / {len(test_ds):,}")
    print(f"process RSS        : {proc.memory_info().rss/1e9:.1f} GB")
    print(f"system RAM used    : {psutil.virtual_memory().percent:.0f}%", flush=True)

    train_loader, _, _ = create_dataloaders(
        train_samples=train_ds, val_samples=val_ds, test_samples=test_ds,
        batch_size=cfg.training.batch_size, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    scaler = torch.amp.GradScaler(device) if cfg.training.mixed_precision else None
    lossf = torch.nn.MSELoss()
    celoss = torch.nn.CrossEntropyLoss()

    print(f"device             : {device}  |  params {params:,}")
    print(f"batch size         : {cfg.training.batch_size}")
    print(f"steps/epoch        : {len(train_loader):,}\n", flush=True)

    times, t_last = [], None
    for i, batch in enumerate(train_loader):
        if i >= args.steps:
            break
        xs = {k: v.to(device, non_blocking=True) for k, v in batch.items()
              if k.startswith("x_") or k == "assessment_features"}
        y = batch["target"].to(device, non_blocking=True)

        d = batch["direction_target"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast(device):
                out = model(xs)
                loss = (lossf(out["return_pred"].float().view(-1), y.view(-1))
                        + celoss(out["direction_logits"].float(), d))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        else:
            out = model(xs)
            loss = (lossf(out["return_pred"].view(-1), y.view(-1))
                    + celoss(out["direction_logits"], d))
            loss.backward(); opt.step()

        if device == "cuda":
            torch.cuda.synchronize()
        now = time.time()
        if t_last is not None:
            times.append(now - t_last)
        t_last = now
        if (i + 1) % 20 == 0:
            print(f"  step {i+1}/{args.steps}", flush=True)

    steady = times[args.warmup:] if len(times) > args.warmup else times
    per_step = sum(steady) / len(steady)
    steps = len(train_loader)

    print(f"\nsteady-state       : {per_step*1000:.0f} ms/step "
          f"({cfg.training.batch_size/per_step:.0f} samples/s)")
    if len(times) > args.warmup:
        warm = sum(times[:args.warmup]) / args.warmup
        print(f"first {args.warmup} steps      : {warm*1000:.0f} ms/step "
              f"({warm/per_step:.1f}x slower -- page-cache misses)")
    print(f"process RSS        : {proc.memory_info().rss/1e9:.1f} GB")
    print(f"system RAM used    : {psutil.virtual_memory().percent:.0f}%")
    if device == "cuda":
        print(f"peak VRAM          : {torch.cuda.max_memory_allocated()/1e9:.2f} GB "
              f"of {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    epoch_min = steps * per_step / 60
    print(f"\nPROJECTED EPOCH    : {epoch_min:.0f} min ({epoch_min/60:.1f} h)")
    for n, label in ((20, "likely stop, patience 10"), (50, "full schedule")):
        print(f"  {n:>2} epochs {label:<26}: {epoch_min*n/60:.0f} h")


if __name__ == "__main__":
    main()
