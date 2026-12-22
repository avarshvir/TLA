import torch
import torch.nn as nn
from transformers import AutoModel


class TransformerBaseline(nn.Module):
    """Candidate A: Pretrained concept encoder + permutation-equivariant group Transformer."""

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        group_layers: int = 2,
        group_heads: int = 6,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_dim = self.backbone.config.hidden_size

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # No positional encoding across items -> strictly permutation-equivariant
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=group_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.group_encoder = nn.TransformerEncoder(encoder_layer, num_layers=group_layers)

        # Shared scalar scorer applied independently to each item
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
        item_emb = self._mean_pool(out.last_hidden_state, flat_mask)
        item_emb = item_emb.view(bsz, max_n, -1)

        # Zero out padded item slots before group self-attention
        item_emb = item_emb * item_mask.unsqueeze(-1).type_as(item_emb)

        # PyTorch TransformerEncoder expects True where positions should be IGNORED
        group_out = self.group_encoder(item_emb, src_key_padding_mask=~item_mask)

        logits = self.scorer(group_out).squeeze(-1)  # (B, max_n)
        # Use -1e4 instead of -1e9 so FP16 on Colab T4 never overflows
        logits = logits.masked_fill(~item_mask, -1e4)
        return logits


def _self_test() -> None:
    from src.data.schema import OddOneOutSample
    from src.data.dataset import OddOneOutCollator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = "sentence-transformers/all-MiniLM-L6-v2"

    collator = OddOneOutCollator(backbone, max_item_length=24)
    model = TransformerBaseline(backbone_name=backbone).to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Candidate A parameters: {total_params / 1e6:.2f}M on {device}")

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
    assert logits[0, 4].item() <= -1e3, "Padded slot was not masked properly!"

    # Permutation equivariance test: shuffle s1 items and verify logits follow the exact shuffle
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

    assert torch.allclose(l_orig[perm], l_perm, atol=1e-4), "Permutation equivariance failed!"
    print("Candidate A self-test PASSED (FP16 forward pass, padding mask, and permutation equivariance verified).")


if __name__ == "__main__":
    _self_test()