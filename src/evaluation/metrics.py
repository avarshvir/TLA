from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (lower is better)."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            bin_acc = correctness[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    use_amp: bool = True,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_correct: List[float] = []
    all_conf: List[float] = []

    wn_correct: List[float] = []
    num_correct: List[float] = []

    y_true_items: List[int] = []
    y_pred_items: List[int] = []

    amp_enabled = use_amp and device.startswith("cuda")

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        item_mask = batch["item_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(input_ids, attention_mask, item_mask)

        # Evaluate loss & probabilities in FP32 for numerical stability
        logits_fp32 = logits.float().masked_fill(~item_mask, -1e9)
        loss = F.cross_entropy(logits_fp32, labels, reduction="sum")
        total_loss += loss.item()
        total_samples += labels.size(0)

        probs = F.softmax(logits_fp32, dim=-1)
        preds = logits_fp32.argmax(dim=-1)
        confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)

        all_correct.extend((preds == labels).float().cpu().tolist())
        all_conf.extend(confs.cpu().tolist())

        batch_corr = (preds == labels).float().cpu().tolist()

        for sid, c in zip(batch["ids"], batch_corr):
            if "_wn_" in sid:
                wn_correct.append(c)
            elif "_num_" in sid:
                num_correct.append(c)

        # Order-invariant item-level outlier metrics (handles variable group sizes)
        mask_cpu = item_mask.cpu()
        labels_cpu = labels.cpu()
        preds_cpu = preds.cpu()
        for b in range(labels.size(0)):
            n_items = int(mask_cpu[b].sum().item())
            t_idx = int(labels_cpu[b].item())
            p_idx = int(preds_cpu[b].item())
            for i in range(n_items):
                y_true_items.append(1 if i == t_idx else 0)
                y_pred_items.append(1 if i == p_idx else 0)

    corr_arr = np.array(all_correct, dtype=np.float32)
    conf_arr = np.array(all_conf, dtype=np.float32)

    return {
        "loss": total_loss / max(total_samples, 1),
        "top1_acc": float(corr_arr.mean()) if len(corr_arr) else 0.0,
        "wn_acc": float(np.mean(wn_correct)) if wn_correct else 0.0,
        "num_acc": float(np.mean(num_correct)) if num_correct else 0.0,
        "macro_f1": float(f1_score(y_true_items, y_pred_items, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true_items, y_pred_items, zero_division=0)),
        "recall": float(recall_score(y_true_items, y_pred_items, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true_items, y_pred_items)),
        "mcc": float(matthews_corrcoef(y_true_items, y_pred_items)),
        "ece": compute_ece(conf_arr, corr_arr, n_bins=10),
    }