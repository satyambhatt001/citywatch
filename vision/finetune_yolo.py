"""Fine-tune YOLOv8 for people detection in dense CCTV crowds.

COCO-pretrained YOLOv8 undercounts dense, occluded crowds seen from high CCTV angles. Fine-tuning
on a crowd dataset fixes most of that. Recommended: CrowdHuman (15k train images, heavy occlusion).

1. Download CrowdHuman (https://www.crowdhuman.org/): CrowdHuman_train0[1-3].zip, CrowdHuman_val.zip,
   annotation_train.odgt, annotation_val.odgt. Unzip the images into  data/crowdhuman/images/{train,val}.
2. Convert labels to YOLO format (full-body boxes, one class 'person'):
       python finetune_yolo.py convert --root data/crowdhuman
3. Fine-tune (a GPU is strongly recommended; on a T4 about 2 h for 50 epochs with yolov8s):
       python finetune_yolo.py train --root data/crowdhuman --base yolov8s.pt --epochs 50 --imgsz 960
4. Use the weights:
       python crowd_monitor.py --model runs/crowd/yolov8s-crowdhuman/weights/best.pt --video street.mp4

Your own footage works too: label it in CVAT or Label Studio, export as YOLO, point --root at it.
The script reports person mAP50 and mAP50-95 before and after, so you can see the gain.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def convert(root: Path, box: str = "fbox") -> None:
    """CrowdHuman .odgt -> YOLO txt labels. fbox = full body incl. occluded part (best for counting)."""
    from PIL import Image

    for split in ("train", "val"):
        odgt = root / f"annotation_{split}.odgt"
        img_dir, lab_dir = root / "images" / split, root / "labels" / split
        lab_dir.mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        with open(odgt) as f:
            for line in f:
                rec = json.loads(line)
                img = img_dir / f"{rec['ID']}.jpg"
                if not img.exists():
                    continue
                W, H = Image.open(img).size
                rows = []
                for g in rec.get("gtboxes", []):
                    if g.get("tag") != "person" or g.get("extra", {}).get("ignore", 0) == 1:
                        continue
                    x, y, w, h = g[box]
                    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                    if x1 - x0 < 4 or y1 - y0 < 4:
                        continue
                    rows.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                (lab_dir / f"{rec['ID']}.txt").write_text("\n".join(rows))
                n_img += 1
                n_box += len(rows)
        print(f"{split}: {n_img} images, {n_box} boxes")
    (root / "crowd.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    print(f"wrote {root / 'crowd.yaml'}")


def train(root: Path, base: str, epochs: int, imgsz: int, batch: int, freeze: int) -> None:
    from ultralytics import YOLO

    data = str(root / "crowd.yaml")
    before = YOLO(base).val(data=data, imgsz=imgsz, classes=[0], verbose=False)
    model = YOLO(base)
    name = f"{Path(base).stem}-crowdhuman"
    model.train(
        data=data, epochs=epochs, imgsz=imgsz, batch=batch, project="runs/crowd", name=name, exist_ok=True,
        freeze=freeze,            # freeze the first N layers: keeps COCO features, trains faster on small data
        close_mosaic=10, cos_lr=True, lr0=0.005, patience=15,
        mosaic=1.0, mixup=0.1, scale=0.6, degrees=0, fliplr=0.5,  # crowd-friendly augmentation; no rotation
        max_det=1000,             # dense scenes have hundreds of people
    )
    best = Path("runs/crowd") / name / "weights" / "best.pt"
    after = YOLO(str(best)).val(data=data, imgsz=imgsz, max_det=1000, verbose=False)
    report = {
        "base": base, "weights": str(best),
        "before": {"mAP50": round(float(before.box.map50), 3), "mAP50_95": round(float(before.box.map), 3)},
        "after": {"mAP50": round(float(after.box.map50), 3), "mAP50_95": round(float(after.box.map), 3)},
    }
    (Path("runs/crowd") / name / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--box", choices=["fbox", "vbox"], default="fbox")
    t = sub.add_parser("train")
    t.add_argument("--root", type=Path, required=True)
    t.add_argument("--base", default="yolov8s.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--batch", type=int, default=int(os.getenv("BATCH", 16)))
    t.add_argument("--freeze", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.root, a.box)
    else:
        train(a.root, a.base, a.epochs, a.imgsz, a.batch, a.freeze)


if __name__ == "__main__":
    main()
