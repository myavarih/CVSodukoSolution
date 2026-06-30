from __future__ import annotations

from pathlib import Path

import onnx
import torch
from onnx.external_data_helper import load_external_data_for_model

from src.digit_recognition.config import STAGE2_MODEL_PATH
from src.digit_recognition.model_builder import CombinedSudokuModel, FeatureExtractor


def load_combined_model(
    model_path: str | Path = STAGE2_MODEL_PATH,
    device: str | torch.device = "cpu",
) -> CombinedSudokuModel:
    device = torch.device(device)
    model = CombinedSudokuModel(FeatureExtractor(), FeatureExtractor())
    state = torch.load(Path(model_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def export_torchscript(
    model_path: str | Path = STAGE2_MODEL_PATH,
    output_path: str | Path = "stage2_final.ts",
    device: str | torch.device = "cpu",
) -> Path:
    model = load_combined_model(model_path, device=device)
    sample = torch.randn(1, 1, 28, 28, device=next(model.parameters()).device)
    scripted = torch.jit.trace(model, sample)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))
    return output_path


def export_onnx(
    model_path: str | Path = STAGE2_MODEL_PATH,
    output_path: str | Path = "stage2_final.onnx",
    device: str | torch.device = "cpu",
) -> Path:
    model = load_combined_model(model_path, device=device)
    sample = torch.randn(1, 1, 28, 28, device=next(model.parameters()).device)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["cell"],
        output_names=["logits"],
        export_params=True,
        opset_version=17,  # legacy exporter; 18 triggers dynamo path in torch ≥ 2.x
        dynamic_axes={"cell": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    # Consolidate external data (if torch split weights into a .data file) into
    # a single self-contained .onnx file so the export artifact is one file.
    data_file = output_path.with_suffix(".onnx.data")
    if data_file.exists():
        proto = onnx.load(str(output_path), load_external_data=False)
        load_external_data_for_model(proto, str(output_path.parent))
        onnx.save_model(proto, str(output_path), save_as_external_data=False)
        data_file.unlink(missing_ok=True)

    return output_path
