"""Convert official GenImage folders into a balanced ImageFolder dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from tqdm import tqdm


DEFAULT_GENERATORS = ["ADM", "BigGAN", "glide", "Midjourney", "stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "VQDM", "wukong"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def files(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS) if path.exists() else []


def choose(items: list[Path], limit: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    return sorted(items[:limit])


def split_root(generator_root: Path, split: str) -> Path:
    """Support both the documented and nested archive layouts."""
    for candidate in (generator_root / split, generator_root / "imagenet_ai" / split):
        if candidate.exists():
            return candidate
    return generator_root / split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True, help="GenImage root containing generator folders")
    p.add_argument("--output-dir", type=Path, default=Path("data_highres"))
    p.add_argument("--limit-per-generator", type=int, default=1000)
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_dir.exists():
        raise FileNotFoundError(args.source_dir)
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = {"fake": 0, "real": 0}
        for gi, generator in enumerate(args.generators):
            root = split_root(args.source_dir / generator, split)
            selected = {
                "fake": choose(files(root / "ai"), args.limit_per_generator, args.seed + gi),
                "real": choose(files(root / "nature"), args.limit_per_generator, args.seed + 1000 + gi),
            }
            for label, items in selected.items():
                for index, source in enumerate(tqdm(items, desc=f"{split}/{generator}/{label}", leave=False)):
                    target = args.output_dir / split / label / f"{gi:02d}_{generator.replace(' ', '_')}_{index:06d}{source.suffix.lower()}"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(source, target)
                    counts[split][label] += 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(args.source_dir), "generators": args.generators, "limit_per_generator": args.limit_per_generator, "seed": args.seed, "counts": counts}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
