"""Build the fixed image sample used by E2-E4: one ImageNetV2 image per class (1,000 images).

Reads the downloaded archive without unpacking it as a whole. For each class one image is chosen with a
seeded random generator, resized so that its shorter side is 256 pixels (bilinear, anti-aliased), centre
cropped to 256 x 256 and stored as uint8. Experiments later take 224 x 224 windows out of these.

The archive is untrusted input: only regular files with an image extension are read, nothing is written
under a name taken from the archive except a sanitised copy of the chosen images.

Run:  python -I prepare_imagenetv2.py --tar ../data/downloads/imagenetv2-matched-frequency.tar.gz \
          --sample-dir ../data/imagenetv2_sample --npz ../data/imagenetv2_1000.npz
"""
import argparse
import io
import os
import re
import tarfile

import numpy as np
from PIL import Image

EXT = (".jpeg", ".jpg", ".png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True)
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--npz", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--exclude-npz", default=None, help="an earlier sample; its images are never chosen again")
    args = p.parse_args()
    excluded = set()
    if args.exclude_npz:
        excluded = {str(n).split("_", 1)[1] for n in np.load(args.exclude_npz)["names"]}

    os.makedirs(args.sample_dir, exist_ok=False)  # must be a new, empty directory

    by_class = {}
    with tarfile.open(args.tar, "r:*") as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(EXT):
                continue
            parts = m.name.split("/")
            if len(parts) != 3 or not parts[1].isdigit():
                continue
            if re.sub(r"[^A-Za-z0-9._-]", "_", parts[2]) in excluded:
                continue
            by_class.setdefault(int(parts[1]), []).append(m.name)
    assert sorted(by_class) == list(range(1000)), f"expected classes 0..999, got {len(by_class)}"

    rng = np.random.default_rng(args.seed)
    chosen = {c: sorted(names)[rng.integers(len(names))] for c, names in sorted(by_class.items())}
    wanted = {name: c for c, name in chosen.items()}

    images = np.zeros((1000, 3, args.size, args.size), dtype=np.uint8)
    names = [""] * 1000
    with tarfile.open(args.tar, "r:*") as tf:
        for m in tf:
            c = wanted.get(m.name)
            if c is None or not m.isfile():
                continue
            raw = tf.extractfile(m).read()
            safe = f"{c:04d}_" + re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(m.name))
            with open(os.path.join(args.sample_dir, safe), "wb") as f:
                f.write(raw)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            s = args.size / min(w, h)
            im = im.resize((max(args.size, round(w * s)), max(args.size, round(h * s))), Image.BILINEAR)
            w, h = im.size
            left, top = (w - args.size) // 2, (h - args.size) // 2
            im = im.crop((left, top, left + args.size, top + args.size))
            images[c] = np.asarray(im).transpose(2, 0, 1)
            names[c] = safe
    assert all(names), "some classes were not read"
    np.savez(args.npz, images=images, labels=np.arange(1000), names=np.array(names), seed=args.seed)
    print(f"saved {images.shape} to {args.npz}; mean pixel {images.mean():.1f}")


if __name__ == "__main__":
    main()
