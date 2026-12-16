"""Check CPU package versions and optionally require a bfloat16-capable CUDA device."""

import argparse
import importlib
import platform
from importlib.metadata import version
from pathlib import Path

from littlelearner_calib.study import load_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    args = parser.parse_args()
    print("Python", platform.python_version(), platform.system(), platform.machine())
    for name in ("numpy", "matplotlib", "pyyaml", "littlelearner-calib"):
        print(name, version(name))
    s = load_study(args.config, simulated=not args.gpu)
    print(f"{len(s.questions)} paired items, {s.expected} records, output {s.output}")
    if not args.gpu:
        print("CPU checks only. No model inference or CUDA validation.")
        return
    try:
        torch = importlib.import_module("torch")
        tf = importlib.import_module("transformers")
    except ImportError as exc:
        raise SystemExit("Install GPU extras via uv sync --locked --extra gpu") from exc
    print("torch", torch.__version__, "transformers", tf.__version__, "CUDA", torch.version.cuda)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Check driver and CUDA_VISIBLE_DEVICES.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA device lacks BF16 support")
    free, total = torch.cuda.mem_get_info(0)
    print(
        torch.cuda.get_device_name(0), "GiB free/total", round(free / 2**30, 2), round(total / 2**30, 2)
    )


if __name__ == "__main__":
    main()
