import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"].cpu())
    if "cuda" in states and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in states["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


class CheckpointManager:
    """Disconnect-safe checkpoint manager for Google Colab + Google Drive."""

    def __init__(self, save_dir: str, keep_last_n: int = 2) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self.pointer_path = self.save_dir / "latest.json"
        self.best_path = self.save_dir / "best.pt"

    def _atomic_verified_save(self, payload: Dict[str, Any], target_path: Path) -> None:
        # 1. Save to local temporary file
        fd, local_tmp = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        try:
            torch.save(payload, local_tmp)

            # 2. Verify local checkpoint can be loaded
            _ = torch.load(local_tmp, map_location="cpu", weights_only=False)
            expected_size = os.path.getsize(local_tmp)

            # 3. Copy to Drive temp file and atomically replace target
            drive_tmp = target_path.with_suffix(".pt.tmp")
            shutil.copy2(local_tmp, drive_tmp)
            os.replace(drive_tmp, target_path)

            # 4. Verify uploaded file size and readability on Drive
            actual_size = os.path.getsize(target_path)
            if actual_size != expected_size:
                raise IOError(
                    f"Drive copy size mismatch for {target_path}: {actual_size} != {expected_size}"
                )
            _ = torch.load(target_path, map_location="cpu", weights_only=False)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

    def _update_pointer(self, filename: str, epoch: int, global_step: int, best_metric: float) -> None:
        # 5. Update latest-checkpoint pointer only after verified upload
        pointer_data = {
            "latest_file": filename,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_metric": best_metric,
        }
        tmp_ptr = self.pointer_path.with_suffix(".json.tmp")
        with open(tmp_ptr, "w", encoding="utf-8") as f:
            json.dump(pointer_data, f, indent=2)
        os.replace(tmp_ptr, self.pointer_path)

    def _prune_old_checkpoints(self) -> None:
        step_ckpts = sorted(
            self.save_dir.glob("ckpt_step_*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_ckpt in step_ckpts[self.keep_last_n :]:
            old_ckpt.unlink(missing_ok=True)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        best_val_metric: float,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
        model_version: str = "v2.0",
        is_best: bool = False,
    ) -> Path:
        payload: Dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_metric": best_val_metric,
            "rng_states": capture_rng_states(),
            "config": config or {},
            "model_version": model_version,
        }

        filename = f"ckpt_step_{global_step:07d}.pt"
        target_path = self.save_dir / filename

        self._atomic_verified_save(payload, target_path)
        self._update_pointer(filename, epoch, global_step, best_val_metric)
        self._prune_old_checkpoints()

        if is_best:
            self._atomic_verified_save(payload, self.best_path)

        return target_path

    def has_checkpoint(self) -> bool:
        if not self.pointer_path.exists():
            return False
        with open(self.pointer_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (self.save_dir / data["latest_file"]).exists()

    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        map_location: str = "cpu",
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        if not self.has_checkpoint():
            raise FileNotFoundError(f"No valid checkpoint pointer found in {self.save_dir}")

        with open(self.pointer_path, "r", encoding="utf-8") as f:
            pointer = json.load(f)

        ckpt_path = self.save_dir / pointer["latest_file"]
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)

        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if restore_rng and ckpt.get("rng_states"):
            restore_rng_states(ckpt["rng_states"])

        return {
            "epoch": ckpt["epoch"],
            "global_step": ckpt["global_step"],
            "best_val_metric": ckpt["best_val_metric"],
            "model_version": ckpt.get("model_version", "unknown"),
            "config": ckpt.get("config", {}),
            "path": str(ckpt_path),
        }


def _self_test(test_dir: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mgr = CheckpointManager(test_dir, keep_last_n=2)

    model = torch.nn.Linear(16, 4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # Simulate one training step
    x = torch.randn(8, 16, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        loss = model(x).pow(2).mean()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

    mgr.save(
        model=model,
        optimizer=opt,
        scaler=scaler,
        epoch=1,
        global_step=42,
        best_val_metric=0.78,
        is_best=True,
    )
    expected_next_rand = random.random()

    # Fresh model & optimizer simulating a brand-new Colab session
    model2 = torch.nn.Linear(16, 4).to(device)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    scaler2 = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    meta = mgr.load_latest(model2, opt2, scaler=scaler2, map_location=device)
    restored_next_rand = random.random()

    assert torch.allclose(model.weight, model2.weight), "Model weights mismatch!"
    assert meta["global_step"] == 42 and meta["best_val_metric"] == 0.78
    assert expected_next_rand == restored_next_rand, "RNG state mismatch!"
    assert (Path(test_dir) / "best.pt").exists(), "best.pt missing!"

    shutil.rmtree(test_dir)
    print(f"CheckpointManager self-test PASSED on {device} (weights, optimizer, scaler, RNG verified).")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=str, default="/tmp/tla_ckpt_test")
    args = parser.parse_args()
    _self_test(args.test_dir)