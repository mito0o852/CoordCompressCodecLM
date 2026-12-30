"""Run the two public repositories side by side, with results in a fresh directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LM = HERE.parent
PARENT = LM.parent
CODEC = PARENT / "CoordCompressCodec"


def run(directory, *arguments):
    print("+", directory.name, *arguments, flush=True)
    env = os.environ.copy()
    env.setdefault("RAYON_NUM_THREADS", "2")
    subprocess.run([sys.executable, *arguments], cwd=directory, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "structured", "all"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=Path, help="First parquet shard of the pinned TinyStories split")
    parser.add_argument("--with-images", action="store_true", help="Check the two original image fixtures as well")
    args = parser.parse_args()
    if args.mode != "all" and (args.shard or args.with_images):
        parser.error("--shard and --with-images apply only to --mode all")
    if args.mode == "all":
        if not args.shard or not args.shard.is_file():
            parser.error("Supply the pinned TinyStories shard via --shard")
        expected = json.loads((LM / "outputs/minimum_tinystories.json").read_text())["shard_sha256"]
        digest = hashlib.sha256()
        with args.shard.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            parser.error("TinyStories shard differs from the reference input.")
        for tool in ("brotli", "zstd"):
            if not shutil.which(tool):
                parser.error(f"Missing executable: {tool}")
    if not shutil.which("c++"):
        parser.error("Install a C++17 compiler named c++")
    run(LM, HERE / "verify.py")
    out = args.output.resolve()
    if out.exists():
        parser.error("Choose a new output directory to preserve earlier measurements.")
    if args.mode != "smoke":
        names = ["apache_logs"] if args.mode == "structured" else [
            "alice.txt", "apache_logs", "posts.json", "iris.csv", "flights.csv"
        ]
        if args.with_images:
            names.extend(["example_png.png", "example_jpg_low_quality.jpg"])
        for name in names:
            if not (PARENT / "sample_data" / name).is_file():
                parser.error(f"Missing input {name}. See reproduction/README.md.")
    out.mkdir(parents=True)
    run(CODEC, "archive.py", "build")
    for repo in (CODEC, LM):
        run(repo, "-m", "unittest", "discover", "-s", "tests")
    run(CODEC, "scripts/paper_examples.py")
    if args.mode == "smoke":
        return

    run(LM, "compare_minimum.py", "--work", out / "lm", "--output", out / "structured")
    run(LM, "compare_bpe.py", "--work", out / "bpe", "--reports", out / "structured",
        "--output", out / "bpe_controls.json")
    if args.mode == "structured":
        run(LM, HERE / "verify.py", "--replay", out, "--structured-only")
        return
    shard = args.shard.resolve()
    image_args = [] if args.with_images else ["--skip-images"]
    run(CODEC, "benchmark_archive.py", "--work", out / "archive", "--shard", shard,
        "--output", out / "archive_results.json", *image_args)
    run(PARENT, CODEC / "minimum_byte_experiment.py", "--mix", "--work", out / "bytes",
        "--output", out / "minimum_bytes.json")
    for mode in ("standard", "scale", "full"):
        option = [] if mode == "standard" else ["--" + mode]
        run(LM, "minimum_coordinate_experiment.py", "--shard", shard,
            "--work", out / "tables", "--output", out / (mode + ".json"), *option)
    run(LM, "scripts/check_story_overlap.py", "--shard", shard, "--tables", out / "tables",
        "--output", out / "overlap.json")
    run(LM, HERE / "verify.py", "--replay", out, *image_args)


if __name__ == "__main__":
    main()
