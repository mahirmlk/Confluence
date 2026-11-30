"""Build the pure-Python ml-core wheel with stable archive timestamps."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tomllib
from pathlib import Path

from setuptools.build_meta import build_wheel


def main() -> int:
    package_root = Path(__file__).resolve().parents[1]
    with (package_root / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)["project"]
    distribution = project["name"].replace("-", "_")
    version = project["version"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir == package_root or package_root in output_dir.parents:
        parser.error("--output-dir must be outside packages/ml-core")
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("SOURCE_DATE_EPOCH", "1704067200")
    working_directory = Path.cwd()
    try:
        os.chdir(package_root)
        wheel_name = build_wheel(str(output_dir))
    finally:
        os.chdir(working_directory)

    expected_name = f"{distribution}-{version}-py3-none-any.whl"
    if wheel_name != expected_name:
        raise RuntimeError(f"Expected {expected_name}, received {wheel_name}")
    wheel = output_dir / wheel_name
    if not wheel.is_file():
        raise FileNotFoundError(f"Expected built wheel not found: {wheel}")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(f"wheel={wheel}")
    print(f"bytes={wheel.stat().st_size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
