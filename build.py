"""Build both pinned native components and then assemble the RTP PPU wheel."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from pack import build


ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "components.json").read_text())


def run(*args, cwd, env=None):
    subprocess.run(args, cwd=cwd, env=env, check=True)


def fetch_archive(component, destination):
    repo = component["repository"].removeprefix("https://github.com/")
    url = f"https://codeload.github.com/{repo}/tar.gz/{component['revision']}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != component["sha256"]:
        raise ValueError(f"Source archive digest mismatch: {repo}")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError(f"Source staging directory is not empty: {destination}")
    subprocess.run(
        ["tar", "-xz", "--strip-components=1", "-C", destination],
        input=data,
        check=True,
    )


def prepare_nopad(stage):
    pins = SOURCES["nopad"]
    fetch_archive(pins["deepgemm"], stage)
    actlize = stage / "third-party/actlize_v1.0.0"
    fmt = stage / "third-party/fmt"
    fetch_archive(pins["actlize"], actlize)
    fetch_archive(pins["fmt"], fmt)
    run("patch", "-p1", "-i", ROOT / "nopad/isolate_no_pad.patch", cwd=stage)
    shutil.copytree(ROOT / "nopad/csrc", stage / "csrc", dirs_exist_ok=True)
    shutil.copyfile(ROOT / "nopad/setup.py", stage / "setup.py")
    package = stage / "rtp_ppu_int8_nopad"
    shutil.copytree(ROOT / "nopad/rtp_ppu_int8_nopad", package)
    include = package / "include"
    shutil.copytree(stage / "deep_gemm/include/deep_gemm", include / "deep_gemm")
    shutil.copytree(actlize / "include", include / "actlize_v1.0.0")
    shutil.copytree(actlize / "tools", include / "actlize_v1.0.0/tools")
    licenses = stage / "licenses"
    licenses.mkdir()
    for source, name in (
        (stage / "LICENSE", "DEEPGEMM-LICENSE.txt"),
        (actlize / "LICENSE.txt", "ACTLIZE-LICENSE.txt"),
        (fmt / "LICENSE", "FMT-LICENSE.txt"),
    ):
        shutil.copyfile(source, licenses / name)


def build_from_source(out):
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 12)):
        raise SystemExit("Build with Linux x86-64 and the Python 3.12 PPU environment.")
    sdk = Path(os.environ["PPU_SDK"]).resolve()
    if not (sdk / "bin/hgcc").is_file():
        raise SystemExit("PPU_SDK must be the PPU SDK 2.2 root.")
    import torch

    if torch.__version__.split("+")[0] != "2.11.0":
        raise SystemExit("Use the PPU build of PyTorch 2.11.0.")
    env = dict(os.environ, PPU_SDK=str(sdk), PYTHON_BIN=sys.executable, CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory(prefix="rtp-ppu-kernel-") as temp:
        work = Path(temp)
        qsa = work / "qsa"
        qsa.mkdir()
        run("git", "init", "--quiet", cwd=qsa)
        run("git", "fetch", "--depth=1", SOURCES["qsa"]["repository"], SOURCES["qsa"]["revision"], cwd=qsa)
        run("git", "checkout", "--detach", "FETCH_HEAD", cwd=qsa)
        qsa_dist = work / "qsa-dist"
        run("bash", "ppu_qsa/build-wheel.sh", qsa_dist, cwd=qsa, env=env)
        nopad = work / "nopad"
        nopad_dist = work / "nopad-dist"
        prepare_nopad(nopad)
        run(sys.executable, "setup.py", "bdist_wheel", "--dist-dir", nopad_dist, cwd=nopad, env=env)
        qsa_wheel, = qsa_dist.glob("*.whl")
        nopad_wheel, = nopad_dist.glob("*.whl")
        receipt = build(qsa_wheel, nopad_wheel, out, build_number=SOURCES["build_number"])
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    build_from_source(parser.parse_args().out)
