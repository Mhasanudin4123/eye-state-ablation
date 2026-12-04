"""Write the color-photograph boxes that Appendix B actually scored.

The rows follow load_voc and the split crop in eval_external_voc (margin 0.3,
no histogram equalization). A row is written only when the annotation and the
photograph both exist, which is the rule used at evaluation time.

python src/export_color_boxes.py
"""
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops

from eval_external_voc import load_voc, make_crops

ROOT = Path(__file__).resolve().parents[1]
VOC = ROOT / "data" / "dataset"
SCORED = ROOT / "results" / "E4" / "boxes.csv"
MARGIN = 0.3


def crop_box(cx, cy, side):
    half = side / 2
    return (int(cx - half), int(cy - half), int(cx + half), int(cy + half))


def split_crops(xmin, ymin, xmax, ymax, margin=MARGIN):
    w, h = xmax - xmin, ymax - ymin
    side = max(w / 2, h) * (1 + margin)
    cy = (ymin + ymax) / 2
    left = crop_box(xmin + w / 4, cy, side)
    right = crop_box(xmin + 3 * w / 4, cy, side)
    return left, right


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unmatched(root):
    xml_only, image_only = [], []
    for split, folder in (("train", "train_annotations"), ("test", "test_annotations")):
        images = {p.name for p in (root / "eye image" / f"{split}_image").glob("*.jpg")}
        noted = set()
        for xml in (root / "annotations_xml" / folder).glob("*.xml"):
            name = xml.stem + ".jpg"
            noted.add(name)
            if name not in images:
                xml_only.append(f"{split}/{xml.name}")
        for name in sorted(images - noted):
            image_only.append(f"{split}/{name}")
    return xml_only, image_only


def main():
    df = load_voc(VOC)
    scored = pd.read_csv(SCORED)
    scored_name = scored.image.map(lambda p: Path(p).name)
    if not (
        scored_name.tolist() == df.image.map(lambda p: Path(p).name).tolist()
        and scored.box_id.tolist() == df.box_id.tolist()
        and scored.label.tolist() == df.label.tolist()
        and scored[["xmin", "ymin", "xmax", "ymax"]].to_numpy().tolist()
        == df[["xmin", "ymin", "xmax", "ymax"]].to_numpy().tolist()
    ):
        raise SystemExit("scored boxes.csv does not match the current annotation files")

    crops = make_crops(df, "split", MARGIN, 0)
    cache = {}
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        path = Path(r.image)
        if path not in cache:
            cache[path] = (sha256(path), path.stat().st_size, Image.open(path).convert("L"))
        digest, nbytes, image = cache[path]
        left, right = split_crops(r.xmin, r.ymin, r.xmax, r.ymax)
        got = [image.crop(left), image.crop(right)]
        for a, b in zip(got, crops[i]):
            if a.size != b.size or ImageChops.difference(a, b).getbbox() is not None:
                raise SystemExit(f"crop mismatch at {path.name} box {r.box_id}")
        rows.append(dict(
            file=path.name, split=r.src, sha256=digest, bytes=nbytes,
            width=image.size[0], height=image.size[1], box_id=int(r.box_id),
            class_name=r.cls, xmin=int(r.xmin), ymin=int(r.ymin),
            xmax=int(r.xmax), ymax=int(r.ymax),
            left_xmin=left[0], left_ymin=left[1], left_xmax=left[2], left_ymax=left[3],
            right_xmin=right[0], right_ymin=right[1], right_xmax=right[2], right_ymax=right[3],
        ))

    out = pd.DataFrame(rows)
    width = out.xmax - out.xmin
    height = out.ymax - out.ymin
    xml_only, image_only = unmatched(VOC)
    print(f"boxes={len(out)} images={out.file.nunique()} "
          f"open={int((out.class_name == 'OpenEyes').sum())} "
          f"closed={int((out.class_name == 'ClosedEyes').sum())}")
    print(f"median_box={width.median():.0f}x{height.median():.0f} "
          f"image_size={sorted(out.groupby('file')[['width', 'height']].first().apply(tuple, axis=1).unique())}")
    print(f"xml_without_image={len(xml_only)} image_without_xml={len(image_only)}")
    for name in xml_only + image_only:
        print("excluded", name)

    destinations = [
        ROOT / "results" / "E4" / "color_eye_boxes.csv",
        ROOT / "manuscript_P3" / "supplement" / "color_eye_boxes.csv",
        ROOT / "code_deposit" / "results" / "E4" / "color_eye_boxes.csv",
    ]
    payload = out.to_csv(index=False, lineterminator="\n")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    for dest in destinations:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload, encoding="utf-8", newline="\n")
        dest.with_suffix(".csv.sha256").write_text(digest + "  color_eye_boxes.csv\n", encoding="utf-8", newline="\n")
    print("sha256", digest)


if __name__ == "__main__":
    main()
