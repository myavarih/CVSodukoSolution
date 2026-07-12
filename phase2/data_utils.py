import numpy as np


def load_npz_dataset(path):
    data = np.load(path)
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
    )
