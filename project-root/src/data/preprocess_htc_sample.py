import json
import time

import numpy as np
from sklearn.model_selection import train_test_split

RAW_X = "datasets/raw/htc/htc_x_small.npy"
RAW_Y = "datasets/raw/htc/htc_y_small.npy"
OUT_DIR = "datasets/processed/htc"
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CLASS_NAMES = [
    "still",
    "walk",
    "run",
    "bike",
    "car",
    "bus",
    "train",
    "subway",
]


def main() -> None:
    x = np.load(RAW_X).astype(np.float32)
    y = np.load(RAW_Y).astype(np.int64)

    assert x.ndim == 3, f"expected 3d x, got {x.shape}"
    assert x.shape[0] == y.shape[0], f"x/y mismatch {x.shape} vs {y.shape}"

    n_classes = len(np.unique(y))
    y_onehot = np.eye(n_classes, dtype=np.float32)[y]

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x, y_onehot, test_size=VAL_RATIO + TEST_RATIO, random_state=SEED, stratify=y
    )
    val_size = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=1.0 - val_size, random_state=SEED, stratify=y_tmp.argmax(axis=1)
    )

    np.savez(f"{OUT_DIR}/train.npz", x=x_train, y=y_train)
    np.savez(f"{OUT_DIR}/val.npz", x=x_val, y=y_val)
    np.savez(f"{OUT_DIR}/test.npz", x=x_test, y=y_test)

    counts = {name: int(np.sum(y == i)) for i, name in enumerate(CLASS_NAMES)}

    manifest = {
        "dataset": "htc_sample",
        "source": "https://drive.google.com/drive/folders/1pDdGNzo02vFl9Nyz4HQWd0UyvTy_tw1o",
        "window_size": int(x.shape[1]),
        "n_channels": int(x.shape[2]),
        "n_classes": n_classes,
        "class_names": CLASS_NAMES,
        "split": {"train": int(x_train.shape[0]), "val": int(x_val.shape[0]), "test": int(x_test.shape[0])},
        "class_counts": counts,
        "seed": SEED,
        "processed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    with open("datasets/metadata/htc_sample_processed.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()