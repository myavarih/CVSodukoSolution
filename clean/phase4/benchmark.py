from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from clean.phase2.config import STAGE2_MODEL_PATH
from clean.phase4.export_utils import export_onnx, export_torchscript, load_combined_model

WARMUP = 10
ROUNDS = 200
BATCH  = 81   # one full Sudoku grid worth of cells


def _total_size_mb(path: Path) -> float:
    """Sum size of path and any accompanying .data sidecar (ONNX external data)."""
    size = path.stat().st_size
    sidecar = path.with_suffix(".onnx.data")
    if sidecar.exists():
        size += sidecar.stat().st_size
    return size / (1024 * 1024)


def _time_model(fn, warmup: int = WARMUP, rounds: int = ROUNDS) -> float:
    """Return mean latency in ms over `rounds` calls after `warmup` discarded calls."""
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(rounds):
        fn()
    return (time.perf_counter() - start) / rounds * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark the phase 2 model")
    parser.add_argument("--model",   type=Path, default=Path(STAGE2_MODEL_PATH), help="PyTorch state dict")
    parser.add_argument("--out-dir", type=Path, default=Path("phase4_exports"),  help="Directory for artifacts")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torchscript_path = export_torchscript(args.model, args.out_dir / "stage2_final.ts")
    onnx_path        = export_onnx(args.model, args.out_dir / "stage2_final.onnx")

    model  = load_combined_model(args.model, device="cpu")
    sample = torch.randn(BATCH, 1, 28, 28)

    with torch.no_grad():
        pytorch_ms = _time_model(lambda: model(sample))
        scripted   = torch.jit.load(str(torchscript_path), map_location="cpu")
        scripted_ms = _time_model(lambda: scripted(sample))

    onnx_ms = None
    try:
        import onnxruntime as ort
        session    = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        sample_np  = sample.numpy()
        onnx_ms    = _time_model(lambda: session.run(None, {input_name: sample_np}))
    except Exception:
        onnx_ms = None

    report = {
        "batch_size":           BATCH,
        "pytorch_model_mb":     round(_total_size_mb(Path(args.model)), 3),
        "torchscript_mb":       round(_total_size_mb(torchscript_path), 3),
        "onnx_mb":              round(_total_size_mb(onnx_path), 3),
        "pytorch_cpu_ms":       round(pytorch_ms, 3),
        "torchscript_cpu_ms":   round(scripted_ms, 3),
        "onnx_cpu_ms":          None if onnx_ms is None else round(onnx_ms, 3),
        "notes": (
            f"Batch={BATCH} (one full Sudoku grid). "
            f"Warmup={WARMUP} rounds discarded. "
            "ONNX size includes consolidated weights (no external .data file)."
        ),
    }
    report_path = args.out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
