"""Verify the source inventory and the contents of GearVLA wheels."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def check_source(root: Path) -> None:
    manifest = json.loads((root / "docs/release/provenance.json").read_text(encoding="utf-8"))
    records = manifest["files"]
    paths = [entry["path"] for entry in records]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate path in the provenance inventory.")
    expected = [(entry["path"], entry["sha256"]) for entry in records]
    expected.extend(
        (entry["local_path"], entry["sha256"])
        for entry in manifest["license_verifications"].values()
    )
    for relative, wanted in expected:
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != wanted:
            raise ValueError(f"{relative}: recorded {wanted}, found {actual}")
    geometry = manifest["external_dependencies"]["VGGT"]
    pin = (root / geometry["install_requirement"]).read_text(encoding="utf-8").strip()
    if pin != f'vggt @ git+{geometry["repository"]}.git@{geometry["revision"]}':
        raise ValueError("VGGT installation requirement disagrees with the inventory.")
    adapter = root / geometry["local_adapter"]
    allowed = {adapter.name, "UPSTREAM.md", "LICENSE.txt"}
    contents = {
        p.relative_to(adapter.parent).as_posix()
        for p in adapter.parent.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if contents != allowed:
        raise ValueError(f"Unexpected VGGT distribution contents: {sorted(contents ^ allowed)}")
    print(f"{len(records)} source hashes and {len(expected) - len(records)} license hashes match")


def check_wheel(wheel: Path, root: Path) -> None:
    client = wheel.name.startswith("gear_vla_client-")
    package = "gear_vla_client" if client else "gear_vla"
    client_root = root / "packages/gear-vla-client"
    project = client_root if client else root
    source = project / "src"
    code = {
        path.relative_to(source).as_posix(): path
        for path in (source / package).rglob("*.py")
    }
    project_name = "gear-vla-client" if client else "gear-vla"
    notices = {"THIRD_PARTY_NOTICES.md": project / "THIRD_PARTY_NOTICES.md"}
    license_dirs = [client_root / "licenses"]
    if not client:
        license_dirs.append(root / "third_party/licenses")
        for name in ("docs/release/provenance.json", "docs/release/third_party_audit.md",
                     "requirements/vggt.txt"):
            notices[name] = root / name
        fast = root / "third_party/physical_intelligence_fast"
        for path in fast.iterdir():
            if path.is_file():
                notices[f"physical_intelligence_fast/{path.name}"] = path
        for path in (root / "configs").glob("*/gear_vla_*.yaml"):
            notices[path.relative_to(root).as_posix()] = path
        notices["configs/stage2/_libero_suite.yaml"] = root / "configs/stage2/_libero_suite.yaml"
        for name in ("README.md", "convert_data.py", "client.py", "train.yaml", "policy.yaml"):
            relative = f"examples/custom_robot/{name}"
            notices[relative] = root / relative
    for directory in license_dirs:
        for path in directory.iterdir():
            if path.is_file():
                notices[f"licenses/{path.name}"] = path

    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(
            "__pycache__" in name or name.endswith((".pyc", ".pyo")) for name in names
        ):
            raise ValueError(f"{wheel.name}: duplicate members or bytecode")
        actual = {n for n in names if n.startswith(package + "/") and n.endswith(".py")}
        if actual != set(code):
            raise ValueError(f"{wheel.name}: unexpected or missing modules: {sorted(actual ^ set(code))}")
        for name, path in code.items():
            if archive.read(name) != path.read_bytes():
                raise ValueError(f"{wheel.name}: stale Python source: {name}")
        for relative, path in notices.items():
            suffix = f".data/data/share/{project_name}/{relative}"
            matches = [n for n in names if n.endswith(suffix)]
            if len(matches) != 1 or archive.read(matches[0]) != path.read_bytes():
                raise ValueError(f"{wheel.name}: missing or different file: {relative}")
        if not client:
            base = "gear_vla/models/iflybot_vlm/modeling/vggt/"
            for filename in ("LICENSE.txt", "UPSTREAM.md"):
                if archive.read(base + filename) != (source / base / filename).read_bytes():
                    raise ValueError(f"{wheel.name}: different geometry notice: {filename}")
    print(f"{wheel.name}: {len(code)} Python files and {len(notices)} data/notice files match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="*", type=Path)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    check_source(repository)
    for file in args.wheels:
        check_wheel(file, repository)
