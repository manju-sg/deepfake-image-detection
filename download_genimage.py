"""Download selected official GenImage generator archives from Google Drive."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DRIVE_URL = "https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS?usp=sharing"
AVAILABLE = {
    "ADM": "ADM",
    "BigGAN": "BigGAN",
    "glide": "glide",
    "Midjourney": "Midjourney",
    "sdv4": "stable_diffusion_v_1_4",
    "sdv5": "stable_diffusion_v_1_5",
    "VQDM": "VQDM",
    "wukong": "wukong",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generators", nargs="+", required=True, choices=sorted(AVAILABLE))
    parser.add_argument("--drive-url", default=DRIVE_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gdown = [sys.executable, "-m", "gdown"]
    listing = json.loads(subprocess.check_output(gdown + ["--folder", "--json", args.drive_url], text=True))
    selected_roots = {AVAILABLE[name] for name in args.generators}
    selected = [item for item in listing if item["path"].split("/", 1)[0] in selected_roots]
    if not selected:
        raise RuntimeError("No matching files found. Check the Drive listing or generator names.")
    print(f"Selected {len(selected)} archive parts for: {', '.join(args.generators)}")
    for item in selected:
        target = args.output_dir / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0:
            print(f"Skipping existing: {target}")
            continue
        subprocess.run(gdown + ["--continue", item["url"], "-O", str(target)], check=True)
    print(f"Downloaded archives to {args.output_dir}")


if __name__ == "__main__":
    main()
