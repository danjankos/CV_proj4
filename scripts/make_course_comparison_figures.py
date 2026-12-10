"""Assemble the report's archived dense and Full/Sparse rendering panels."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCENES = (("waymo_405841", "Waymo-405841"), ("dl3dv_2", "DL3DV-2"), ("re10k_1", "RE10K-1"))
INITIALIZERS = ("colmap", "vggt", "vggt_omega")


def read(path):
    return json.loads(path.read_text())


def image(path):
    with Image.open(path) as opened:
        return opened.convert("RGB")


def raster_key(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def panels(archive):
    groups = {"dense": [], "s3po": []}
    provenance = []
    for key, scene_name in SCENES:
        source = archive / "data/scenes" / key
        metadata = read(source / "scene.json")
        test = sorted(metadata["splits"]["test"])
        position = len(test) // 2
        frame = test[position]
        actual = image(source / "images" / metadata["frames"][frame]["file"])
        dense, sparse = {}, {}
        record = dict(scene=key, frame=frame, dense={}, s3po={})
        for method in INITIALIZERS:
            root = archive / "outputs/part1" / key / method / "gs_zn"
            view_name = f"{position:05d}.png"
            directory = root / "test/ours_30000"
            reference = image(directory / "gt" / view_name)
            expected = actual.resize(reference.size)
            assert raster_key(reference) == raster_key(expected), (key, method, frame)
            render = image(directory / "renders" / view_name)
            psnr = read(root / "per_view.json")["ours_30000"]["PSNR"][view_name]
            dense[method] = (render, psnr)
            record["dense"][method] = dict(psnr=psnr, image_sha256=raster_key(render), size=list(render.size))
        groups["dense"].append((scene_name, frame, [(reference, None), *dense.values()]))

        for method in ("full", "sparse"):
            root = archive / "outputs/part2" / key / f"s3po_{method}"
            pair = image(root / "eval_renders" / f"{frame:05d}.png")
            width, height = pair.width // 2, pair.height
            reference = pair.crop((width, 0, width * 2, height))
            assert raster_key(reference) == raster_key(actual.resize(reference.size)), (key, method, frame)
            render = pair.crop((0, 0, width, height))
            score = next(row for row in read(root / "eval.json")["per_view"] if row["frame"] == frame)
            sparse[method] = (render, score["psnr"])
            record["s3po"][method] = dict(score=score, image_sha256=raster_key(render), size=list(render.size))
        groups["s3po"].append((scene_name, frame, [(reference, None), *sparse.values()]))
        provenance.append(record)
    return groups, provenance


def draw_panel(path, labels, rows, font_family):
    font = ImageFont.truetype(font_family, 26)
    small = ImageFont.truetype(font_family, 21)
    columns = len(labels)
    label_width, gutter, header = 182, 10, 45
    cell_w, cell_h = 290, 162
    width = label_width + columns * (cell_w + gutter) - gutter
    height = header + len(rows) * (cell_h + gutter)
    canvas = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(labels):
        x = label_width + j * (cell_w + gutter)
        draw.text((x + cell_w / 2, 19), label, font=font, fill="#173451", anchor="mm")
    for i, (scene, frame, images) in enumerate(rows):
        y = header + i * (cell_h + gutter)
        draw.text((0, y + cell_h / 2 - 13), scene, font=small, fill="#173451", anchor="lm")
        draw.text((0, y + cell_h / 2 + 15), f"Frame {frame}", font=small, fill="#4e6072", anchor="lm")
        for j, (img, psnr) in enumerate(images):
            x = label_width + j * (cell_w + gutter)
            inset = ImageOps.fit(img, (cell_w, cell_h), method=Image.Resampling.LANCZOS)
            canvas.paste(inset, (x, y))
            if psnr is not None:
                label = f"{psnr:.2f} dB"
                text_w = int(draw.textlength(label, font=small))
                draw.rectangle((x + cell_w - text_w - 16, y + cell_h - 33, x + cell_w, y + cell_h), fill="#192e42")
                draw.text((x + cell_w - 8, y + cell_h - 16), label, font=small, fill="#ffffff", anchor="rm")
    canvas.save(path, quality=91, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT)
    parser.add_argument("--font", default="DejaVuSans.ttf")
    args = parser.parse_args()
    images, records = panels(args.archive)
    figures = ROOT / "docs/report/figures"
    draw_panel(figures / "dense_comparison.jpg", ("Reference", "COLMAP", "VGGT", "VGGT-Ω"), images["dense"], args.font)
    draw_panel(figures / "s3po_comparison.jpg", ("Reference", "S3PO-GS Full", "S3PO-GS Sparse"), images["s3po"], args.font)
    (ROOT / "results/course/report_panels.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
