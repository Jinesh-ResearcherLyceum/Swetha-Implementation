"""Reproducibility and Integrity Audit for X-ETG Implementation.

Validates:
1. Environment specifications (Python, PyTorch, CUDA, OS).
2. Checkpoint and model artifact cryptographic hashes (SHA-256).
3. Processed dataset split integrity and checksums.
4. Generated result figures and table files.
"""

from pathlib import Path
import sys
import hashlib
import json
import platform

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def compute_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def run_audit() -> dict:
    audit = {
        "platform": platform.platform(),
        "python_version": sys.version,
        "artifacts": {},
        "results": {},
        "splits": {},
    }

    try:
        import torch
        audit["torch_version"] = torch.__version__
        audit["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            audit["gpu_device"] = torch.cuda.get_device_name(0)
    except ImportError:
        audit["torch_version"] = None

    # Checkpoint and Atlas
    for name, path in [
        ("convlstm_best_checkpoint", PROJECT_ROOT / "checkpoints" / "convlstm_best.pt"),
        ("increment_atlas", PROJECT_ROOT / "artifacts" / "increment_atlas.npz"),
        ("atlas_metadata", PROJECT_ROOT / "artifacts" / "atlas_metadata.json"),
    ]:
        if path.exists():
            audit["artifacts"][name] = {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
            }

    # Results and Figures
    res_dir = PROJECT_ROOT / "results"
    if res_dir.exists():
        for f in res_dir.iterdir():
            if f.is_file():
                audit["results"][f.name] = {
                    "size_bytes": f.stat().st_size,
                    "sha256": compute_sha256(f),
                }

    # Splits
    splits_dir = PROJECT_ROOT / "processed_data" / "splits"
    if splits_dir.exists():
        for f in splits_dir.iterdir():
            if f.is_file():
                audit["splits"][f.name] = {
                    "size_bytes": f.stat().st_size,
                    "sha256": compute_sha256(f),
                }

    out_file = res_dir / "reproducibility_audit.json"
    with open(out_file, "w", encoding="utf-8") as fp:
        json.dump(audit, fp, indent=2)

    print(f"Reproducibility audit saved to {out_file}")
    return audit


if __name__ == "__main__":
    run_audit()

