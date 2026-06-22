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

from clean.phase2.config import CHECKPOINT_DIR, DATASET_PATH, FT_DATASET_PATH, FT_RUN_DIR, LOGS_ROOT, PLOTS_ROOT, RUN_DIR, SEED, STAGE1_MODEL_PATH, STAGE2_MODEL_PATH, make_run_stamp
from clean.phase2.data_utils import load_npz_dataset
from clean.phase2.dataset_builder import build_dataset
from clean.phase2.evaluation_utils import evaluate_dual_branch_model, evaluate_finetuned_model, plot_history, set_plot_dir, show_wrong_predictions
from clean.phase2.fine_tuning_utils import build_ft_train_dataset, build_ft_val_dataset, build_finetune_model, compute_class_weights, load_finetune_dataset, compile_and_train
from clean.phase2.model_builder import build_dual_branch_model
from clean.phase2.training_utils import build_train_dataset, build_val_dataset, train_dual_branch_model


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    run_stamp = make_run_stamp()
    run_plots_root = PLOTS_ROOT / run_stamp
    run_logs_root = LOGS_ROOT / run_stamp
    run_dir = Path(RUN_DIR) / run_stamp
    ft_run_dir = Path(FT_RUN_DIR) / run_stamp
    checkpoint_dir = run_dir / "checkpoints"
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(ft_run_dir, exist_ok=True)
    os.makedirs(run_plots_root, exist_ok=True)
    os.makedirs(run_logs_root, exist_ok=True)

    log_path = run_logs_root / "run.log"
    with open(log_path, "a", encoding="utf-8") as log_file:
        with redirect_stdout(_Tee(sys.stdout, log_file)), redirect_stderr(_Tee(sys.stderr, log_file)):
            set_plot_dir(run_plots_root)
            _main(run_dir, checkpoint_dir, ft_run_dir, run_plots_root, device)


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


def _main(run_dir, checkpoint_dir, ft_run_dir, plots_root, device):

    if not os.path.exists(DATASET_PATH):
        build_dataset(DATASET_PATH)

    X_train, y_train, X_val, y_val, X_test, y_test = load_npz_dataset(DATASET_PATH)
    print(X_train.shape)
    print(X_val.shape)
    print(X_test.shape)

    train_ds = build_train_dataset(X_train, y_train)
    val_ds = build_val_dataset(X_val, y_val)

    model, feature_a, feature_b = build_dual_branch_model()
    history = train_dual_branch_model(model, train_ds, val_ds, str(run_dir), str(checkpoint_dir), device=device)
    plot_history(history, "Stage 1")
    torch.save(model.state_dict(), STAGE1_MODEL_PATH)
    evaluate_dual_branch_model(model, build_val_dataset(X_test, y_test), y_test, device=device)

    X_ft_train, y_ft_train, X_ft_val, y_ft_val, X_ft_test, y_ft_test = load_finetune_dataset(FT_DATASET_PATH)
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

    combined_model = build_finetune_model(feature_a, feature_b)
    history_phase1 = compile_and_train(combined_model, ft_train_ds, ft_val_ds, class_weight_dict, run_dir=str(ft_run_dir), phase=1, device=device)
    for p in combined_model.feature_a.parameters():
        p.requires_grad = True
    for p in combined_model.feature_b.parameters():
        p.requires_grad = True
    history_phase2 = compile_and_train(combined_model, ft_train_ds, ft_val_ds, class_weight_dict, run_dir=str(ft_run_dir), phase=2, device=device)
    plot_history(history_phase1, "Phase 1 (classifier only)")
    plot_history(history_phase2, "Phase 2 (full fine-tune)")
    torch.save(combined_model.state_dict(), STAGE2_MODEL_PATH)
    print(f"Saved final combined model to {STAGE2_MODEL_PATH}")

    y_pred = evaluate_finetuned_model(combined_model, build_ft_val_dataset(X_ft_test, y_ft_test), y_ft_test, X_ft_test, device=device)
    show_wrong_predictions(X_ft_test, y_ft_test, y_pred)


if __name__ == "__main__":
    main()
