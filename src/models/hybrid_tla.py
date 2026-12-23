import torch
import torch.nn as nn
from transformers import AutoModel

from src.models.arem import AREMLayer


class CfCCell(nn.Module):
    """Closed-form Continuous-time (CfC) liquid cell for iterative state settling."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.LayerNorm(input_dim + hidden_dim),
            nn.Linear(input_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.ff1 = nn.Linear(hidden_dim, hidden_dim)
        self.ff2 = nn.Linear(hidden_dim, hidden_dim)
        self.time_a = nn.Linear(hidden_dim, hidden_dim)
        self.time_b = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, u: torch.Tensor, h: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        v = self.backbone(torch.cat([h, u], dim=-1))
        ff1 = torch.tanh(self.ff1(v))
        ff2 = torch.tanh(self.ff2(v))
        t_interp = torch.sigmoid(self.time_a(v) * dt + self.time_b(v))
        delta = ff1 * (1.0 - t_interp) + t_interp * ff2
        return h + delta


class HybridTLAModel(nn.Module):
    """Candidate D: Pretrained encoder + iterative AREM <-> Liquid (CfC or GRU) settling."""

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cell_type: str = "cfc",
        num_steps: int = 3,
        rel_dim: int = 256,
        ffn_dim: int = 768,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if cell_type not in {"cfc", "gru"}:
            raise ValueError(f"Unsupported cell_type: {cell_type}")

        self.cell_type = cell_type
        self.num_steps = num_steps

        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_dim = self.backbone.config.hidden_size

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Single weight-tied AREM layer applied iteratively across K ticks
        self.arem = AREMLayer(
            hidden_dim=hidden_dim,
            rel_dim=rel_dim,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        if cell_type == "cfc":
            self.cell = CfCCell(input_dim=hidden_dim, hidden_dim=hidden_dim, dropout=dropout)
        else:
            self.cell = nn.GRUCell(input_size=hidden_dim, hidden_size=hidden_dim)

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
        z = self._mean_pool(out.last_hidden_state, flat_mask).view(bsz, max_n, -1)
        mask_f = item_mask.unsqueeze(-1).type_as(z)
        z = z * mask_f

        hidden_dim = z.size(-1)
        for _ in range(self.num_steps):
            rel_signal = self.arem(z, item_mask)
            if self.cell_type == "cfc":
                z = self.cell(rel_signal, z, dt=1.0)
            else:
                z_next = self.cell(
                    rel_signal.reshape(bsz * max_n, hidden_dim),
                    z.reshape(bsz * max_n, hidden_dim),
                )
                z = z_next.view(bsz, max_n, hidden_dim)
            z = z * mask_f

        logits = self.scorer(z).squeeze(-1)
        logits = logits.masked_fill(~item_mask, -1e4)
        return logits


def _self_test() -> None:
    from src.data.schema import OddOneOutSample
    from src.data.dataset import OddOneOutCollator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = "sentence-transformers/all-MiniLM-L6-v2"
    collator = OddOneOutCollator(backbone, max_item_length=24)

    s1 = OddOneOutSample(
        id="t1", items=["apple", "mango", "banana", "carrot"], odd_index=3,
        reason_category="fruit", split_group="g1"
    )
    s2 = OddOneOutSample(
        id="t2", items=["python", "java", "c++", "rust", "html"], odd_index=4,
        reason_category="code", split_group="g2", context="programming languages"
    )
    batch = collator([s1, s2])

    for ctype in ("cfc", "gru"):
        model = HybridTLAModel(backbone_name=backbone, cell_type=ctype, freeze_backbone=True).to(device).eval()
        head_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Hybrid TLA ({ctype.upper()}) params: {head_params / 1e6:.2f}M head / {total_params / 1e6:.2f}M total")

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["item_mask"].to(device),
            )
        assert logits.shape == (2, 5) and not torch.isnan(logits).any()
        assert logits[0, 4].item() <= -1e3

        perm = [2, 0, 3, 1]
        s1_perm = OddOneOutSample(
            id="t1p", items=[s1.items[i] for i in perm], odd_index=perm.index(s1.odd_index),
            reason_category="fruit", split_group="g1"
        )
        b_orig, b_perm = collator([s1]), collator([s1_perm])
        with torch.no_grad():
            l_orig = model(b_orig["input_ids"].to(device), b_orig["attention_mask"].to(device), b_orig["item_mask"].to(device))[0]
            l_perm = model(b_perm["input_ids"].to(device), b_perm["attention_mask"].to(device), b_perm["item_mask"].to(device))[0]
        assert torch.allclose(l_orig[perm], l_perm, atol=1e-4), f"{ctype} permutation equivariance failed!"

    print("Hybrid TLA (CfC & GRU) self-tests PASSED.")


if __name__ == "__main__":
    _self_test()