from __future__ import annotations

from pathlib import Path

import torch

from clean.phase2.model_builder import CombinedSudokuModel, FeatureExtractor
from clean.phase2.config import STAGE2_MODEL_PATH


def load_combined_model(model_path: str | Path = STAGE2_MODEL_PATH, device: str | torch.device = "cpu") -> CombinedSudokuModel:
    device = torch.device(device)
    model = CombinedSudokuModel(FeatureExtractor(), FeatureExtractor())
    state = torch.load(Path(model_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def export_torchscript(model_path: str | Path = STAGE2_MODEL_PATH, output_path: str | Path = "stage2_final.ts", device: str | torch.device = "cpu") -> Path:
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

    sample = torch.randn(
        1,
        1,
        28,
        28,
        device=next(model.parameters()).device,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["cell"],
        output_names=["logits"],
        export_params=True,
        opset_version=18,
        dynamic_axes={
            "cell": {0: "batch"},
            "logits": {0: "batch"},
        },
    )

    return output_path

