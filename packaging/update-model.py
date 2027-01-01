#!/usr/bin/env python3
"""Download the configured Whisper model into the repository bundle."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "whisper-model.json"


def load_config():
    if CONFIG.exists():
        with CONFIG.open(encoding="utf-8") as stream:
            return json.load(stream)
    return {"repo": "Systran/faster-whisper-base", "revision": "main"}


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=config.get("repo", "Systran/faster-whisper-base"),
        help="Hugging Face repo ID or faster-whisper model name",
    )
    parser.add_argument(
        "--revision",
        default=config.get("revision", "main"),
        help="branch, tag, or commit to download (default: configured revision)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(ROOT / "models"),
        help="model cache directory (default: repository models/ folder)",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "pylibs"))
    try:
        from faster_whisper.utils import download_model
    except ImportError as error:
        parser.error(f"cannot import bundled faster-whisper: {error}; run prel run update-libs")

    snapshot = download_model(
        args.repo,
        cache_dir=os.path.abspath(args.models_dir),
        revision=args.revision,
    )
    resolved = Path(snapshot).name
    config.update({
        "repo": args.repo,
        "revision": args.revision,
        "resolved_revision": resolved,
    })

    temporary = CONFIG.with_name(CONFIG.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, CONFIG)
    print(f"Downloaded {args.repo} at {resolved} into {args.models_dir}")
    print(f"Updated {CONFIG}")


if __name__ == "__main__":
    main()
