import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.checkpointing.manager import CheckpointManager
from src.data.dataset import OddOneOutCollator, OddOneOutDataset
from src.evaluation.metrics import evaluate_model
from src.models.baseline import TransformerBaseline

from src.models.arem import AREMModel

from src.models.hybrid_tla import HybridTLAModel


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    item_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Mask-aware cross-entropy that smooths ONLY over valid items."""

    logits_fp32 = logits.float().masked_fill(~item_mask, -1e9)
    log_probs = F.log_softmax(logits_fp32, dim=-1)

    nll = -log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)

    if label_smoothing <= 0.0:
        return nll.mean()

    valid_f = item_mask.float()

    safe_log_probs = log_probs.masked_fill(~item_mask, 0.0)

    smooth_loss = -(
        safe_log_probs * valid_f
    ).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)

    return (
        (1.0 - label_smoothing) * nll
        + label_smoothing * smooth_loss
    ).mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: torch.nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("backbone.")
    ]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def format_metrics(prefix: str, m: Dict[str, float]) -> str:
    return (
        f"{prefix} | loss={m['loss']:.4f} | top1={m['top1_acc']:.2%} "
        f"(wn={m['wn_acc']:.1%}, num={m['num_acc']:.1%}) | "
        f"f1={m['macro_f1']:.4f} | mcc={m['mcc']:.4f} | ece={m['ece']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TLA Candidate A on Odd-One-Out splits.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "arem", "tla_cfc", "tla_gru"],
        default="baseline"
    )
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-item-length", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    data_dir = Path(args.data_dir)
    train_ds = OddOneOutDataset(str(data_dir / "train.jsonl"))
    val_ds = OddOneOutDataset(str(data_dir / "val.jsonl"))
    test_fam_ds = OddOneOutDataset(str(data_dir / "test_familiar.jsonl"))
    test_unseen_ds = OddOneOutDataset(str(data_dir / "test_unseen.jsonl"))

    collator = OddOneOutCollator(args.backbone, max_item_length=args.max_item_length)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=use_amp
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=use_amp
    )
    test_fam_loader = DataLoader(
        test_fam_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=use_amp
    )
    test_unseen_loader = DataLoader(
        test_unseen_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=use_amp
    )

    if args.model == "arem":
        model = AREMModel(
            backbone_name=args.backbone,
            freeze_backbone=args.freeze_backbone,
        ).to(device)

    elif args.model == "tla_cfc":
        model = HybridTLAModel(
            backbone_name=args.backbone,
            cell_type="cfc",
            freeze_backbone=args.freeze_backbone,
        ).to(device)

    elif args.model == "tla_gru":
        model = HybridTLAModel(
            backbone_name=args.backbone,
            cell_type="gru",
            freeze_backbone=args.freeze_backbone,
        ).to(device)

    else:
        model = TransformerBaseline(
            backbone_name=args.backbone,
            freeze_backbone=args.freeze_backbone,
        ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Device: {device} | Mode: {'FROZEN' if args.freeze_backbone else 'DIFF-LR'} | "
        f"Params: {trainable_params / 1e6:.2f}M trainable / {total_params / 1e6:.2f}M total"
    )

    optimizer = build_optimizer(model, args.backbone_lr, args.head_lr, args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = max(1, updates_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_mgr = CheckpointManager(args.save_dir, keep_last_n=2)
    start_epoch = 0
    global_step = 0
    best_val_acc = -1.0

    if args.resume and ckpt_mgr.has_checkpoint():
        meta = ckpt_mgr.load_latest(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
        )
        start_epoch = meta["epoch"] + 1
        global_step = meta["global_step"]
        best_val_acc = meta["best_val_metric"]
        print(
            f"Resumed from {meta['path']} -> next epoch={start_epoch + 1}, "
            f"global_step={global_step}, best_val_acc={best_val_acc:.2%}"
        )

    history = []
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            item_mask = batch["item_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids, attention_mask, item_mask)

            loss = masked_cross_entropy(
                logits,
                labels,
                item_mask,
                label_smoothing=args.label_smoothing,
            )
            scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            running_loss += loss.item()
            n_batches += 1

            is_update_step = (step % args.grad_accum == 0) or (step == len(train_loader))
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                prev_scale = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # Step LR scheduler only if optimizer actually stepped (no FP16 overflow skip)
                if not use_amp or scaler.get_scale() >= prev_scale:
                    scheduler.step()
                global_step += 1

            pbar.set_postfix(train_loss=f"{running_loss / n_batches:.4f}")

        val_metrics = evaluate_model(model, val_loader, device=device, use_amp=use_amp)
        is_best = val_metrics["top1_acc"] > best_val_acc
        if is_best:
            best_val_acc = val_metrics["top1_acc"]

        ckpt_mgr.save(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_val_metric=best_val_acc,
            config=vars(args),
            model_version=f"{args.model}_v1",
            is_best=is_best,
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(n_batches, 1),
            "val": val_metrics,
        }
        history.append(record)
        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | train_loss={record['train_loss']:.4f} | "
            f"{format_metrics('VAL', val_metrics)}{star}"
        )

    # Final evaluation using the best saved checkpoint
    best_ckpt = torch.load(Path(args.save_dir) / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    fam_metrics = evaluate_model(model, test_fam_loader, device=device, use_amp=use_amp)
    unseen_metrics = evaluate_model(model, test_unseen_loader, device=device, use_amp=use_amp)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    )
    elapsed_min = (time.time() - t0) / 60.0

    print("\n=== FINAL TEST RESULTS (BEST CHECKPOINT) ===")
    print(format_metrics("TEST_FAMILIAR", fam_metrics))
    print(format_metrics("TEST_UNSEEN  ", unseen_metrics))
    print(f"Elapsed: {elapsed_min:.2f} min | Peak VRAM: {peak_vram_mb:.1f} MB")

    report = {
        "args": vars(args),
        "best_val_acc": best_val_acc,
        "test_familiar": fam_metrics,
        "test_unseen": unseen_metrics,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_min": elapsed_min,
        "history": history,
    }
    report_path = Path(args.save_dir) / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to: {report_path}")


if __name__ == "__main__":
    main()