import os
import sys
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import torch

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from src.digit_recognition.config import (
    FT_DATASET_PATH,
    FT_RUN_DIR,
    KAGGLE_DATASET_PATH,
    LOGS_ROOT,
    PLOTS_ROOT,
    RUN_DIR,
    SEED,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    make_run_stamp,
)
from src.digit_recognition.data_utils import load_npz_dataset
from src.digit_recognition.dataset_builder import build_dataset
from src.digit_recognition.evaluation_utils import (
    evaluate_finetuned_model,
    plot_history,
    set_plot_dir,
    show_wrong_predictions,
)
from src.digit_recognition.fine_tuning_utils import (
    build_ft_train_dataset,
    build_ft_val_dataset,
    compute_class_weights,
    load_finetune_dataset,
    compile_and_train,
)
from src.digit_recognition.model_builder import CombinedSudokuModel


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    run_stamp = make_run_stamp()
    run_plots_root = PLOTS_ROOT / run_stamp
    run_logs_root = LOGS_ROOT / run_stamp
    run_dir = Path(RUN_DIR) / run_stamp
    ft_run_dir = Path(FT_RUN_DIR) / run_stamp
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(ft_run_dir, exist_ok=True)
    os.makedirs(run_plots_root, exist_ok=True)
    os.makedirs(run_logs_root, exist_ok=True)

    log_path = run_logs_root / "run.log"
    with open(log_path, "a", encoding="utf-8") as log_file:
        with (
            redirect_stdout(_Tee(sys.stdout, log_file)),
            redirect_stderr(_Tee(sys.stderr, log_file)),
        ):
            set_plot_dir(run_plots_root)
            _main(run_dir, ft_run_dir, run_plots_root, device)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _main(run_dir, ft_run_dir, plots_root, device):

    if not os.path.exists(KAGGLE_DATASET_PATH):
        build_dataset(KAGGLE_DATASET_PATH)

    X_train, y_train, X_val, y_val, X_test, y_test = load_npz_dataset(KAGGLE_DATASET_PATH)
    print(X_train.shape)
    print(X_val.shape)
    print(X_test.shape)

    # ── Visualize raw dataset samples (from Kaggle sources) ───────────────
    import matplotlib.pyplot as plt

    classes = sorted(np.unique(y_train))
    n_per_class = 5
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(14, 16))
    fig.suptitle("Dataset samples (5 Kaggle datasets + empty cells)", fontsize=14)
    for row, cls in enumerate(classes):
        idx = np.where(y_train == cls)[0]
        chosen = np.random.choice(idx, size=n_per_class, replace=False)
        for col, i in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(X_train[i].squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Class {cls}", fontsize=9, loc="left", pad=2)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_root, "dataset_samples.png"), dpi=160, bbox_inches="tight")
    plt.show()

    # ── Stage 1: train CombinedSudokuModel on Kaggle dataset ──────────────
    stage1_train_ds = build_ft_train_dataset(X_train, y_train)
    stage1_val_ds = build_ft_val_dataset(X_val, y_val)
    stage1_class_weights = compute_class_weights(y_train)

    stage1_model = CombinedSudokuModel()
    history_stage1 = compile_and_train(
        stage1_model,
        stage1_train_ds,
        stage1_val_ds,
        stage1_class_weights,
        run_dir=str(run_dir),
        phase=1,
        device=device,
    )
    plot_history(history_stage1, "Stage 1")
    stage1_model.load_state_dict(
        torch.load(os.path.join(run_dir, "phase1_best.pt"), map_location=device)
    )
    torch.save(stage1_model.state_dict(), STAGE1_MODEL_PATH)
    print(f"Saved best Stage 1 model to {STAGE1_MODEL_PATH}")
    evaluate_finetuned_model(
        stage1_model, build_ft_val_dataset(X_test, y_test), y_test, X_test, device=device
    )

    X_ft_train, y_ft_train, X_ft_val, y_ft_val, X_ft_test, y_ft_test = load_finetune_dataset(
        FT_DATASET_PATH
    )
    print("Fine-tune dataset loaded")
    print(f"  train : {X_ft_train.shape}  labels: {y_ft_train.shape}")
    print(f"  val   : {X_ft_val.shape}  labels: {y_ft_val.shape}")
    print(f"  test  : {X_ft_test.shape}  labels: {y_ft_test.shape}")
    print(f"  classes: {np.unique(y_ft_train)}")

    ft_train_ds = build_ft_train_dataset(X_ft_train, y_ft_train)
    ft_val_ds = build_ft_val_dataset(X_ft_val, y_ft_val)
    class_weight_dict = compute_class_weights(y_ft_train)
    print("Class weights:")
    for cls, w in class_weight_dict.items():
        print(f"  class {cls}: {w:.3f}")

    # ── Stage 2: load Stage 1 pretrained weights, fine-tune on real data ──
    combined_model = CombinedSudokuModel()
    combined_model.load_state_dict(torch.load(STAGE1_MODEL_PATH, map_location=device))
    for p in combined_model.feature_a.parameters():
        p.requires_grad = False
    for p in combined_model.feature_b.parameters():
        p.requires_grad = False
    history_phase1 = compile_and_train(
        combined_model,
        ft_train_ds,
        ft_val_ds,
        class_weight_dict,
        run_dir=str(ft_run_dir),
        phase=1,
        device=device,
    )
    combined_model.load_state_dict(
        torch.load(os.path.join(ft_run_dir, "phase1_best.pt"), map_location=device)
    )
    for p in combined_model.feature_a.parameters():
        p.requires_grad = True
    for p in combined_model.feature_b.parameters():
        p.requires_grad = True
    history_phase2 = compile_and_train(
        combined_model,
        ft_train_ds,
        ft_val_ds,
        class_weight_dict,
        run_dir=str(ft_run_dir),
        phase=2,
        device=device,
    )
    combined_model.load_state_dict(
        torch.load(os.path.join(ft_run_dir, "phase2_best.pt"), map_location=device)
    )
    plot_history(history_phase1, "Phase 1 (classifier only)")
    plot_history(history_phase2, "Phase 2 (full fine-tune)")
    torch.save(combined_model.state_dict(), STAGE2_MODEL_PATH)
    print(f"Saved best Stage 2 model to {STAGE2_MODEL_PATH}")

    y_pred = evaluate_finetuned_model(
        combined_model,
        build_ft_val_dataset(X_ft_test, y_ft_test),
        y_ft_test,
        X_ft_test,
        device=device,
    )
    show_wrong_predictions(X_ft_test, y_ft_test, y_pred)


if __name__ == "__main__":
    main()
