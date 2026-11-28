"""Load CUB for the zero-shot experiments: one aligned record per image.

For each of the 11,788 images this gives its ResNet-101 feature vector, class
name, split, ten text descriptions and its class's attribute vector.

    from load_cub import load_cub

    cub = load_cub()
    train = cub.splits == "train"
    X, y, text = cub.features[train], cub.labels[train], cub.descriptions[train]
    A = cub.class_attributes[y]  # attribute vector of each training image's class
    cub[0]  # one image as a dict

Run `python load_cub.py` to load everything and print a summary.

Files read, all under data/ (sources are listed in README.md):

    xlsa17/data/CUB/res101.mat                 features, image_files, labels
    xlsa17/data/CUB/att_splits.mat             allclasses_names, att, split indices
    cvpr2016_cub/text_c10/<class>/<image>.txt  ten descriptions per image

Features and attributes are returned exactly as stored: nothing is normalized
or fitted here.

Requires numpy and scipy.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(__file__).resolve().parent / "data"
N_DESCRIPTIONS = 10

# Split name -> index list in att_splits.mat (Proposed Split v2). Together the
# four lists cover every image exactly once.
SPLIT_FIELDS = {
    "train": "train_loc",  # 100 training classes
    "val": "val_loc",  # 50 validation classes
    "test_unseen": "test_unseen_loc",  # 50 test classes, absent from train and val
    "test_seen": "test_seen_loc",  # held-out images of the 150 train+val classes
}

# 56 description lines have U+FFFD where the spaces belong ("this��bird��has").
_MANGLED_SPACES = re.compile("�+")


@dataclass
class CubData:
    """Per-image arrays share their first axis, so one mask or index selects from all."""

    image_paths: np.ndarray  # (N,) str, "<class>/<file>.jpg" relative to CUB images/
    features: np.ndarray  # (N, 2048) float32
    labels: np.ndarray  # (N,) int64, position in `classes`
    class_names: np.ndarray  # (N,) str, classes[labels]
    splits: np.ndarray  # (N,) str, a key of SPLIT_FIELDS
    descriptions: np.ndarray  # (N, 10) object array of str
    classes: list[str]  # allclasses_names; a class's label is its position here
    class_attributes: np.ndarray  # (C, 312) float32, one unit-norm row per class in `classes`

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, i: int) -> dict:
        return {
            "image_path": str(self.image_paths[i]),
            "feature": self.features[i],
            "class_name": str(self.class_names[i]),
            "split": str(self.splits[i]),
            "descriptions": list(self.descriptions[i]),
            "attributes": self.class_attributes[self.labels[i]],
        }


def load_cub(data_dir: Path | str = DATA_DIR) -> CubData:
    data_dir = Path(data_dir)
    xlsa_dir = data_dir / "xlsa17" / "data" / "CUB"
    text_dir = data_dir / "cvpr2016_cub" / "text_c10"
    for path in (xlsa_dir / "res101.mat", xlsa_dir / "att_splits.mat", text_dir):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; see the Data section of README.md")

    res = loadmat(xlsa_dir / "res101.mat", squeeze_me=True)
    att = loadmat(xlsa_dir / "att_splits.mat", squeeze_me=True)

    features = np.ascontiguousarray(res["features"].T, dtype=np.float32)  # stored (2048, N)
    n = len(features)

    # Labels index allclasses_names, which is not in CUB's numeric class order.
    # MATLAB indices are 1-based.
    classes = [str(name) for name in att["allclasses_names"]]
    labels = res["labels"].astype(np.int64) - 1
    if labels.min() < 0 or labels.max() >= len(classes):
        raise ValueError("res101.mat labels fall outside allclasses_names")
    class_names = np.array(classes)[labels]

    # Stored (312, C), columns in allclasses_names order.
    class_attributes = np.ascontiguousarray(att["att"].T, dtype=np.float32)
    if len(class_attributes) != len(classes):
        raise ValueError("att_splits.mat has a different number of attribute vectors and classes")

    splits = np.full(n, "", dtype="U11")
    times_assigned = np.zeros(n, dtype=np.int64)
    for split, field in SPLIT_FIELDS.items():
        index = att[field].astype(np.int64) - 1
        splits[index] = split
        np.add.at(times_assigned, index, 1)
    if not (times_assigned == 1).all():
        raise ValueError(
            f"{(times_assigned != 1).sum()} images are not in exactly one of "
            f"{', '.join(SPLIT_FIELDS.values())}"
        )
    split_classes = {split: set(labels[splits == split].tolist()) for split in SPLIT_FIELDS}
    seen_classes = split_classes["train"] | split_classes["val"]
    if (
        split_classes["train"] & split_classes["val"]
        or split_classes["test_unseen"] & seen_classes
        or not split_classes["test_seen"] <= seen_classes
    ):
        raise ValueError("train, val and test_unseen do not use disjoint classes")

    # Join on the image path: res101.mat stores each image's original location,
    # and its last two components name the description file.
    image_paths = []
    descriptions = np.empty((n, N_DESCRIPTIONS), dtype=object)
    for i, image_file in enumerate(res["image_files"]):
        class_dir, filename = PurePosixPath(str(image_file)).parts[-2:]
        if class_dir != class_names[i]:
            raise ValueError(
                f"{image_file}: label maps to {class_names[i]}, but the path says {class_dir}"
            )
        image_paths.append(f"{class_dir}/{filename}")
        descriptions[i] = _read_descriptions(
            text_dir / class_dir / f"{PurePosixPath(filename).stem}.txt"
        )
    if len(set(image_paths)) != n:
        raise ValueError("res101.mat lists the same image path more than once")

    return CubData(
        image_paths=np.array(image_paths),
        features=features,
        labels=labels,
        class_names=class_names,
        splits=splits,
        descriptions=descriptions,
        classes=classes,
        class_attributes=class_attributes,
    )


def _read_descriptions(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"no description file for image: {path}")
    lines = [
        _MANGLED_SPACES.sub(" ", line).strip()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    lines = [line for line in lines if line]
    if len(lines) != N_DESCRIPTIONS:
        raise ValueError(f"{path}: expected {N_DESCRIPTIONS} descriptions, found {len(lines)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Load CUB and print a summary.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    cub = load_cub(parser.parse_args().data_dir)

    print(
        f"{len(cub)} images | features {cub.features.shape} {cub.features.dtype} | "
        f"{len(cub.classes)} classes | descriptions {cub.descriptions.shape} | "
        f"class attributes {cub.class_attributes.shape}"
    )
    for split in SPLIT_FIELDS:
        mask = cub.splits == split
        print(f"  {split:<12}{mask.sum():>6} images{len(set(cub.labels[mask])):>5} classes")

    example = cub[0]
    print(f"\n{example['image_path']}")
    print(f"  class_name: {example['class_name']}")
    print(f"  split:      {example['split']}")
    print(f"  feature:    {example['feature'][:4].round(3)} ...")
    for description in example["descriptions"]:
        print(f"  - {description}")


if __name__ == "__main__":
    main()
