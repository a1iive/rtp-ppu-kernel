# RTP PPU Kernel

`rtp-ppu-kernel` is a development wheel that installs two independently loaded PPU extensions for RTP-LLM. Its initial version is `0.1.0`.

| Python import | Source | Provides |
| --- | --- | --- |
| `rtp_ppu_qsa` | [QSA recipe in the FlashAttention fork](https://github.com/a1iive/flash-attention-for-sail/tree/1f640515e4bfc30e4dd96010408ed3fa300487a0/ppu_qsa) | BF16 sparse attention with packed query and multiple KV head support |
| `rtp_ppu_int8_nopad` | [T-HEAD DeepGEMM](https://github.com/t-head/DeepGEMM-for-sail/tree/b6f7505b31ec258811600e11f50ad61d4b88b9c2) and the [adapter in this repo](nopad/) | Grouped INT8 GEMM with unpadded inputs |

The checked-in [build number and component pins](components.json) identify the build, source revisions and archive digests. The combined wheel records the component wheel SHA256 values and keeps their native modules, runtime headers, and attribution files. RTP callers choose which module to load based on the operator and device.

## Build from source

Use Linux x86-64, PPU SDK 2.2, Python 3.12 and the PPU build of Torch 2.11.0. Install setuptools, wheel, Ninja and the SDK host build tools. Set `PPU_SDK` to the SDK root and run `python build.py` from this checkout. The build fetches the pinned sources, builds each extension with its component recipe and creates one wheel in `dist/`.

## Assemble existing component wheels

With Python and `wheel` installed, pass the two verified wheels to the packer. It generates a new installation record and prints the resulting digest.

```bash
python pack.py --qsa /path/to/qsa.whl --nopad /path/to/nopad.whl --out dist --build-number 1
```

The result is `rtp_ppu_kernel-0.1.0-1-cp312-cp312-linux_x86_64.whl`, also produced by the current source recipe. Increase the build number for new artifacts with the same version.

[The released build 1](https://rtp-opensource.oss-cn-hangzhou.aliyuncs.com/rtp_llm/ppu/rtp_ppu_kernel-0.1.0-1-cp312-cp312-linux_x86_64.whl#sha256=50ba8cabdf368fccb014bc20608fbda264a25c89740db5f0b4041584c5e9cd2f) was verified by reassembling its original component wheels with `SOURCE_DATE_EPOCH=1796731900`. Their SHA256 values are in the wheel's `rtp_ppu_kernel-0.1.0.dist-info/components.json`.

## Try the development wheel

Install into a fresh PPU test environment with `python -m pip install --no-deps /path/to/rtp_ppu_kernel-0.1.0-1-cp312-cp312-linux_x86_64.whl`. The combined distribution owns the existing `rtp_ppu_qsa` import and the `rtp_ppu_int8_nopad` import. Use a dedicated environment so a standalone package cannot overwrite the same import files.

The current RTP QSA adapter can use the existing QSA import. The no-pad adapter should load `rtp_ppu_int8_nopad.grouped_int8_nopad` for its eligible path when switching the RTP dependency to the combined wheel. Keep the existing `deep_gemm` fallback. Verify both operator calls from the installed artifact before switching the RTP dependency lock.
