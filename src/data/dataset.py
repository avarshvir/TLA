from typing import Any, Dict, List
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.data.schema import OddOneOutSample, load_jsonl


class OddOneOutDataset(Dataset):
    def __init__(self, jsonl_path: str) -> None:
        self.samples: List[OddOneOutSample] = load_jsonl(jsonl_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> OddOneOutSample:
        return self.samples[idx]


class OddOneOutCollator:
    """Pads variable-size item groups to batch max_n and tokenizes in one pass."""

    def __init__(self, tokenizer_name: str, max_item_length: int = 32) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_item_length = max_item_length

    def __call__(self, batch: List[OddOneOutSample]) -> Dict[str, Any]:
        batch_size = len(batch)
        max_n = max(len(s.items) for s in batch)

        flat_texts: List[str] = []
        item_mask = torch.zeros((batch_size, max_n), dtype=torch.bool)
        labels = torch.zeros(batch_size, dtype=torch.long)
        ids: List[str] = []

        for b, sample in enumerate(batch):
            ids.append(sample.id)
            labels[b] = sample.odd_index
            for i in range(max_n):
                if i < len(sample.items):
                    text = sample.items[i]
                    if sample.context:
                        text = f"{sample.context} | {text}"
                    flat_texts.append(text)
                    item_mask[b, i] = True
                else:
                    flat_texts.append("")

        enc = self.tokenizer(
            flat_texts,
            padding=True,
            truncation=True,
            max_length=self.max_item_length,
            return_tensors="pt",
        )

        seq_len = enc["input_ids"].size(1)
        return {
            "ids": ids,
            "input_ids": enc["input_ids"].view(batch_size, max_n, seq_len),
            "attention_mask": enc["attention_mask"].view(batch_size, max_n, seq_len),
            "item_mask": item_mask,
            "labels": labels,
        }