"""Validate the paired images, YOLO boxes and degradation flags in the public demo."""

import csv
from pathlib import Path
import struct


DEMO = Path(__file__).resolve().parents[2] / "UVMDD_demo"
FLAGS = ("overexposure", "blur", "low_contrast", "weak_echo", "clutter")


def read_rows(filename):
    with (DEMO / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_view(image_path, label_path, classes):
    with image_path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Expected a PNG file at {image_path}")
    width, height = struct.unpack(">II", header[16:24])
    if not width or not height:
        raise ValueError(f"Invalid image dimensions at {image_path}")
    labels = {}
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        category, *box = line.split()
        category = int(category)
        if not 0 <= category < len(classes) or category in labels:
            raise ValueError(f"Expected one instance per class in this demo at {label_path}")
        x, y, w, h = map(float, box)
        if not (0 <= x - w / 2 < x + w / 2 <= 1 and 0 <= y - h / 2 < y + h / 2 <= 1):
            raise ValueError(f"Invalid normalized box in {label_path}")
        labels[category] = (x * width, y * height, w * width, h * height)
    return labels


def main():
    classes = (DEMO / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    flags = {}
    for row in read_rows("degradation.csv"):
        key = row["pair_id"], int(row["class_id"])
        if key in flags or any(row[name] not in {"0", "1"} for name in FLAGS):
            raise ValueError(f"Invalid degradation annotation for {key}")
        flags[key] = [name for name in FLAGS if row[name] == "1"]

    for row in read_rows("pairs.csv"):
        pair_id = row["pair_id"]
        print(f'{pair_id} ({row["condition"]})')
        visual = read_view(DEMO / row["vis_image"], DEMO / row["vis_labels"], classes)
        sonar = read_view(DEMO / row["sonar_image"], DEMO / row["sonar_labels"], classes)
        if set(visual) != set(sonar) or set(visual) != set(range(len(classes))):
            raise ValueError(f"Incomplete demo annotations for {pair_id}")
        for category in sorted(visual):
            tags = flags.pop((pair_id, category))
            print(f"  {classes[category]}: {', '.join(tags) or 'clear'}")
    if flags:
        raise ValueError("Found degradation annotations with no matching box")


if __name__ == "__main__":
    main()
