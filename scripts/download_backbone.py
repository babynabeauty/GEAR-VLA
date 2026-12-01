"""Download the pinned GEAR-VLA-9B backbone for training or inference."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from huggingface_hub import snapshot_download


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = yaml.safe_load((root / "configs/artifact_manifest.yaml").read_text(encoding="utf-8"))
    backbone = manifest["artifacts"]["gear_vla_9b"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, default=root / backbone["path"])
    args = parser.parse_args()
    snapshot_download(
        repo_id=urlsplit(backbone["source_url"]).path.strip("/"),
        revision=backbone["revision"],
        local_dir=args.local_dir,
        ignore_patterns=["images/*"],
    )


if __name__ == "__main__":
    main()
