"""Verify the independent server environment and storage policy."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import torch


REQUIRED = (
    "CELLS_LAGUERRE_PROJECT_ROOT",
    "CELLS_LAGUERRE_STORAGE_ROOT",
    "CELLS_LAGUERRE_DATA_ROOT",
    "CELLS_LAGUERRE_CHECKPOINT_ROOT",
    "CELLS_LAGUERRE_RUN_ROOT",
    "TORCH_HOME",
)


def main() -> int:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", "/missing"))
    paths_on_data_disk = all(
        Path(os.environ[name]).as_posix().startswith("/media/Jiali_Wang/Data/cells-laguerre")
        for name in REQUIRED
        if name != "CELLS_LAGUERRE_PROJECT_ROOT" and os.environ.get(name)
    )
    gpu_results = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            device = torch.device("cuda", index)
            x = torch.randn((2048, 2048), device=device, dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize(index)
            gpu_results.append(
                {"index": index, "name": torch.cuda.get_device_name(index), "sample": float(y[0, 0])}
            )
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_results": gpu_results,
        "missing_environment_variables": missing,
        "storage_exists": storage.is_dir(),
        "storage_writable": os.access(storage, os.W_OK),
        "large_paths_on_data_disk": paths_on_data_disk,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    passed = (
        not missing
        and report["cuda_available"]
        and report["gpu_count"] == 2
        and len(gpu_results) == 2
        and report["storage_exists"]
        and report["storage_writable"]
        and paths_on_data_disk
    )
    print("SERVER VERIFICATION PASSED" if passed else "SERVER VERIFICATION FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
