"""Assemble the QSA and INT8 no-pad binaries into one RTP PPU wheel."""

import argparse
import hashlib
import json
import os
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipInfo, ZIP_DEFLATED

from wheel.wheelfile import WheelFile


VERSION = "0.1.0"
TAG = "cp312-cp312-linux_x86_64"
STEM = f"rtp_ppu_kernel-{VERSION}"
DIST_INFO = f"{STEM}.dist-info"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(wheel, name, data):
    entry = ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    wheel.writestr(entry, data, compress_type=ZIP_DEFLATED)


def copy_component(output, path, module, tag):
    licenses = []
    with WheelFile(path) as source:
        metadata = BytesParser().parsebytes(source.read(f"{source.dist_info_path}/METADATA"))
        wheel_metadata = BytesParser().parsebytes(source.read(f"{source.dist_info_path}/WHEEL"))
        if metadata["Name"].replace("-", "_").lower() != module or wheel_metadata.get_all("Tag") != [tag]:
            raise ValueError(f"Unexpected component name or platform tag in {path.name}")
        entries = source.namelist()
        if len(entries) != len(set(entries)):
            raise ValueError(f"Duplicate members in {path.name}")
        native = []
        for name in sorted(entries):
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Invalid component path {name}")
            if name.endswith("/"):
                continue
            if member.parts[0] == module:
                write(output, name, source.read(name))
                if name.endswith(".so"):
                    native.append(name)
            elif member.parts[0] == source.dist_info_path and (
                "LICENSE" in member.name.upper() or member.name in {"NOTICE", "AUTHORS"}
            ):
                target = f"{module}/{member.name}"
                write(output, f"{DIST_INFO}/licenses/{target}", source.read(name))
                licenses.append(target)
        if f"{module}/__init__.py" not in entries or len(native) != 1 or not licenses:
            raise ValueError(f"Missing package, native extension or notices in {path.name}")
        return licenses, {"file": path.name, "sha256": sha256(path), "native": native[0]}


def build(qsa, nopad, destination, *, build_number=None):
    if build_number is not None and build_number < 0:
        raise ValueError("Wheel build number must be nonnegative")
    build_tag = f"-{build_number}" if build_number is not None else ""
    build_header = f"Build: {build_number}\n" if build_number is not None else ""
    filename = f"{STEM}{build_tag}-{TAG}.whl"
    destination.mkdir(parents=True, exist_ok=True)
    result = destination / filename
    with TemporaryDirectory(dir=destination) as temp:
        staged = Path(temp) / filename
        with WheelFile(staged, "w") as output:
            qsa_licenses, qsa_receipt = copy_component(output, qsa, "rtp_ppu_qsa", "cp310-abi3-linux_x86_64")
            nopad_licenses, nopad_receipt = copy_component(output, nopad, "rtp_ppu_int8_nopad", TAG)
            metadata = [
                "Metadata-Version: 2.4",
                "Name: rtp-ppu-kernel",
                f"Version: {VERSION}",
                "Summary: PPU QSA and INT8 no-pad extensions for RTP-LLM",
                "Requires-Python: >=3.12,<3.13",
                "Requires-Dist: torch (==2.11.0)",
                *[f"License-File: {name}" for name in qsa_licenses + nopad_licenses],
                "",
            ]
            write(output, f"{DIST_INFO}/METADATA", ("\n".join(metadata) + "\n").encode())
            write(output, f"{DIST_INFO}/WHEEL", (
                f"Wheel-Version: 1.0\nGenerator: rtp-ppu-kernel\nRoot-Is-Purelib: false\nTag: {TAG}\n"
                f"{build_header}"
            ).encode())
            write(output, f"{DIST_INFO}/top_level.txt", b"rtp_ppu_qsa\nrtp_ppu_int8_nopad\n")
            receipt = {"qsa": qsa_receipt, "nopad": nopad_receipt}
            write(output, f"{DIST_INFO}/components.json", (json.dumps(receipt, indent=2) + "\n").encode())
        with WheelFile(staged) as output:
            for name in output.namelist():
                output.read(name)
        digest = sha256(staged)
        try:
            os.link(staged, result)
        except FileExistsError:
            if sha256(result) != digest:
                raise FileExistsError(f"{result} already exists with different bytes. Select another output directory.")
    return {"wheel": str(result.resolve()), "sha256": digest, "components": receipt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qsa", type=Path, required=True)
    parser.add_argument("--nopad", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-number", type=int)
    args = parser.parse_args()
    print(json.dumps(build(args.qsa, args.nopad, args.out, build_number=args.build_number), indent=2))
