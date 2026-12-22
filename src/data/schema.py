from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
import json


@dataclass
class OddOneOutSample:
    id: str
    items: List[str]
    odd_index: int
    reason_category: str
    split_group: str
    difficulty: str = "medium"
    context: Optional[str] = None
    reason: Optional[str] = None

    def validate(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError("Sample 'id' must be a non-empty string.")
        if not isinstance(self.items, list) or len(self.items) < 3:
            raise ValueError(f"Sample {self.id}: 'items' must contain at least 3 entries.")
        if any(not isinstance(x, str) or not x.strip() for x in self.items):
            raise ValueError(f"Sample {self.id}: all items must be non-empty strings.")
        if len(set(x.strip().lower() for x in self.items)) != len(self.items):
            raise ValueError(f"Sample {self.id}: duplicate items detected in {self.items}.")
        if not (0 <= self.odd_index < len(self.items)):
            raise ValueError(
                f"Sample {self.id}: odd_index {self.odd_index} out of range for {len(self.items)} items."
            )
        if self.difficulty not in {"easy", "medium", "hard"}:
            raise ValueError(f"Sample {self.id}: invalid difficulty '{self.difficulty}'.")
        if not self.split_group:
            raise ValueError(f"Sample {self.id}: 'split_group' is required to prevent split leakage.")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OddOneOutSample":
        sample = cls(**data)
        sample.validate()
        return sample


def save_jsonl(samples: List[OddOneOutSample], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[OddOneOutSample]:
    samples: List[OddOneOutSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(OddOneOutSample.from_dict(json.loads(line)))
    return samples


if __name__ == "__main__":
    demo = OddOneOutSample(
        id="prog_00001",
        context="programming languages",
        items=["Python", "Java", "C++", "HTML"],
        odd_index=3,
        reason_category="programming_language_type",
        split_group="programming_concepts",
        difficulty="easy",
        reason="HTML is a markup language.",
    )
    demo.validate()
    print("Schema self-test passed:", demo.to_dict())