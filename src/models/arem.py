import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class AREMLayer(nn.Module):
    """Adaptive Relational Equilibrium Layer with Leave-One-Out (LOO) consensus."""

    def __init__(
        self,
        hidden_dim: int = 384,
        rel_dim: int = 256,
        ffn_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(hidden_dim)

        # Symmetric pairwise relation encoder: [h_j + h_k, |h_j - h_k|, h_j * h_k]
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, rel_dim),
        )

        # Learned attention weights and scalar coherence over pairs in LOO subset
        self.loo_attn = nn.Linear(rel_dim, 1)
        self.coherence_head = nn.Linear(rel_dim, 1)

        # Deviation & equilibrium refinement: [h_i, G_{-i}, M_i, c_{-i}]
        self.dev_mlp = nn.Sequential(
            nn.Linear(hidden_dim + rel_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.drop1 = nn.Dropout(dropout)

        # Standard pre-norm residual FFN
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, item_mask: torch.Tensor) -> torch.Tensor:
        bsz, n_items, _ = h.shape
        device = h.device
        x = self.norm_in(h)

        # 1. Symmetric pairwise tensor R_{jk}: (B, N, N, rel_dim)
        x_j = x.unsqueeze(2).expand(bsz, n_items, n_items, -1)
        x_k = x.unsqueeze(1).expand(bsz, n_items, n_items, -1)
        pair_feat = torch.cat([x_j + x_k, torch.abs(x_j - x_k), x_j * x_k], dim=-1)
        R = self.pair_mlp(pair_feat)

        # 2. Pair validity & Leave-One-Out mask: (B, N_cand, N_j, N_k)
        eye = torch.eye(n_items, device=device, dtype=torch.bool)
        pair_valid = item_mask.unsqueeze(2) & item_mask.unsqueeze(1) & (~eye.unsqueeze(0))
        not_i = ~eye  # (N_cand, N)
        loo_mask = (
            pair_valid.unsqueeze(1)
            & not_i.unsqueeze(0).unsqueeze(3)
            & not_i.unsqueeze(0).unsqueeze(2)
        )

        # 3. LOO attention-pooled consensus G_{-i} & coherence c_{-i} (FP32 for stability)
        attn_logits = self.loo_attn(R).squeeze(-1)  # (B, N, N)
        masked_logits = attn_logits.unsqueeze(1).float().masked_fill(~loo_mask, -1e9)
        loo_weights = F.softmax(masked_logits.view(bsz, n_items, n_items * n_items), dim=-1)

        R_flat = R.float().view(bsz, n_items * n_items, -1)
        G_loo = torch.bmm(loo_weights, R_flat).to(h.dtype)  # (B, N, rel_dim)

        pair_coh = self.coherence_head(R).squeeze(-1).float().view(bsz, n_items * n_items, 1)
        c_loo = torch.bmm(loo_weights, pair_coh).to(h.dtype)  # (B, N, 1)

        # 4. Mean direct pairwise relation of item i with all valid j != i
        pv_f = pair_valid.float().unsqueeze(-1)
        M_i = ((R.float() * pv_f).sum(dim=2) / pv_f.sum(dim=2).clamp(min=1.0)).to(h.dtype)

        # 5. Residual equilibrium update + FFN
        dev = self.dev_mlp(torch.cat([x, G_loo, M_i, c_loo], dim=-1))
        h = h + self.drop1(dev)
        h = h + self.ffn(self.norm_ffn(h))
        h = h * item_mask.unsqueeze(-1).type_as(h)
        return h


class AREMModel(nn.Module):
    """Candidate C: Pretrained concept encoder + stacked Leave-One-Out AREM."""

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        num_layers: int = 2,
        rel_dim: int = 256,
        ffn_dim: int = 768,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_dim = self.backbone.config.hidden_size

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.arem_layers = nn.ModuleList(
            [
                AREMLayer(
                    hidden_dim=hidden_dim,
                    rel_dim=rel_dim,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.scorer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        item_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_n, seq_len = input_ids.shape
        flat_ids = input_ids.view(bsz * max_n, seq_len)
        flat_mask = attention_mask.view(bsz * max_n, seq_len)

        out = self.backbone(input_ids=flat_ids, attention_mask=flat_mask)
        h = self._mean_pool(out.last_hidden_state, flat_mask).view(bsz, max_n, -1)
        h = h * item_mask.unsqueeze(-1).type_as(h)

        for layer in self.arem_layers:
            h = layer(h, item_mask)

        logits = self.scorer(h).squeeze(-1)
        logits = logits.masked_fill(~item_mask, -1e4)
        return logits


def _self_test() -> None:
    from src.data.schema import OddOneOutSample
    from src.data.dataset import OddOneOutCollator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = "sentence-transformers/all-MiniLM-L6-v2"

    collator = OddOneOutCollator(backbone, max_item_length=24)
    model = AREMModel(backbone_name=backbone, freeze_backbone=True).to(device).eval()

    head_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Candidate C (AREM) params: {head_params / 1e6:.2f}M head / {total_params / 1e6:.2f}M total on {device}")

    s1 = OddOneOutSample(
        id="t1", items=["apple", "mango", "banana", "carrot"], odd_index=3,
        reason_category="fruit", split_group="g1"
    )
    s2 = OddOneOutSample(
        id="t2", items=["python", "java", "c++", "rust", "html"], odd_index=4,
        reason_category="code", split_group="g2", context="programming languages"
    )
    batch = collator([s1, s2])

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["item_mask"].to(device),
        )

    assert logits.shape == (2, 5), f"Unexpected shape: {logits.shape}"
    assert not torch.isnan(logits).any(), "NaNs detected in AREM logits!"
    assert logits[0, 4].item() <= -1e3, "Padded slot not masked!"

    perm = [2, 0, 3, 1]
    s1_perm = OddOneOutSample(
        id="t1p", items=[s1.items[i] for i in perm], odd_index=perm.index(s1.odd_index),
        reason_category="fruit", split_group="g1"
    )
    b_orig = collator([s1])
    b_perm = collator([s1_perm])

    with torch.no_grad():
        l_orig = model(b_orig["input_ids"].to(device), b_orig["attention_mask"].to(device), b_orig["item_mask"].to(device))[0]
        l_perm = model(b_perm["input_ids"].to(device), b_perm["attention_mask"].to(device), b_perm["item_mask"].to(device))[0]

    assert torch.allclose(l_orig[perm], l_perm, atol=1e-4), "AREM permutation equivariance failed!"
    print("Candidate C (AREM) self-test PASSED (FP16, padding mask, and permutation equivariance verified).")


if __name__ == "__main__":
    _self_test()