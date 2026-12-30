#!/usr/bin/env python3
"""Fetch and safely inspect the Wanimo checkpoint ZIP through the authenticated R2 bridge.

This stages artifacts; it does not assume an unknown training checkpoint is a
loadable Transformers model. The report explicitly distinguishes full models,
LoRA adapters, and raw training checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

MAX_DOWNLOAD_BYTES = 3 * 1024**3
MAX_EXTRACTED_BYTES = 3 * 1024**3
CHUNK_SIZE = 1024 * 1024
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt"}
IGNORED_PARTS = {".git", "__pycache__", ".venv", "node_modules"}


def download_package(api_base: str, token: str, destination: Path) -> dict:
    url = api_base.rstrip("/") + "/v1/training/package/download"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
            if response.status != 200:
                raise RuntimeError(f"R2 bridge returned HTTP {response.status}")
            etag = response.headers.get("ETag", "").strip('"')
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Compressed checkpoint ZIP exceeds the 3 GiB safety limit")
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"R2 bridge returned HTTP {exc.code}; check deployment, R2 binding and API key") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Wanimo R2 bridge: {exc.reason}") from exc
    if total == 0:
        raise RuntimeError("R2 returned an empty checkpoint package")
    return {"downloaded_bytes": total, "etag": etag}


def safe_extract(archive: Path, target: Path) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    files = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            raw_name = info.filename
            if not raw_name or "\\" in raw_name:
                raise RuntimeError(f"Unsafe ZIP entry name: {raw_name!r}")
            name = PurePosixPath(raw_name)
            if name.is_absolute() or any(part in {"", ".", ".."} for part in name.parts):
                raise RuntimeError(f"Unsafe ZIP path: {raw_name!r}")
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"ZIP symlinks are not allowed: {raw_name}")
            if info.flag_bits & 0x1:
                raise RuntimeError(f"Encrypted ZIP entries are not supported: {raw_name}")
            if info.is_dir():
                (target / Path(*name.parts)).mkdir(parents=True, exist_ok=True)
                continue
            total += info.file_size
            if total > MAX_EXTRACTED_BYTES:
                raise RuntimeError("Expanded checkpoint package exceeds the 3 GiB safety limit")
            output = target.joinpath(*name.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, output.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=CHUNK_SIZE)
            files.append({"path": name.as_posix(), "size_bytes": info.file_size})
    if not files:
        raise RuntimeError("ZIP contains no files")
    return {"expanded_bytes": total, "file_count": len(files), "files": files}


def inspect_model(root: Path) -> dict:
    files = [p for p in root.rglob("*") if p.is_file() and not (set(p.parts) & IGNORED_PARTS)]
    configs = [p for p in files if p.name == "config.json"]
    weights = [p for p in files if p.suffix.lower() in WEIGHT_SUFFIXES]
    adapters = [p for p in files if p.name == "adapter_config.json"]
    tokenizer = [p for p in files if p.name in {"tokenizer.json", "tokenizer.model", "vocab.json"}]
    if adapters:
        kind = "lora_adapter"
        ready = bool(weights and tokenizer)  # base model is still required
        note = "Adapter files detected. A matching base model and PEFT-compatible runtime are required."
    elif configs and weights and tokenizer:
        kind = "transformers_model_candidate"
        ready = True
        note = "Looks like a Transformers model package; verify architecture, tokenizer and GPU compatibility before serving."
    elif weights:
        kind = "training_checkpoint_or_raw_weights"
        ready = False
        note = "Weights found, but the package lacks the standard config/tokenizer set. Identify the training format and base model before loading."
    else:
        kind = "data_or_incomplete_checkpoint"
        ready = False
        note = "No recognized model weight files were found."
    return {
        "kind": kind,
        "candidate_for_inference": ready,
        "config_files": [p.relative_to(root).as_posix() for p in configs],
        "weight_files": [p.relative_to(root).as_posix() for p in weights],
        "adapter_configs": [p.relative_to(root).as_posix() for p in adapters],
        "tokenizer_files": [p.relative_to(root).as_posix() for p in tokenizer],
        "note": note,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default=os.getenv("WANIMO_API_BASE", ""))
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("WANIMO_MODEL_DIR", "/data/wanimo")))
    args = parser.parse_args()
    token = os.getenv("WANIMO_API_KEY", "")
    if not args.api_base or not token:
        parser.error("Set WANIMO_API_BASE and WANIMO_API_KEY, or pass --api-base (never put the key in source code).")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = args.output_dir / "Wanimo_R2_Model_Package.zip"
    extracted = args.output_dir / "checkpoint"
    try:
        download = download_package(args.api_base, token, archive)
        extraction = safe_extract(archive, extracted)
        model = inspect_model(extracted)
        report = {
            "source": "authenticated Cloudflare R2 bridge",
            "download": download,
            "extraction": {k: v for k, v in extraction.items() if k != "files"},
            "model_inspection": model,
            "status": "staged_for_runtime_validation" if model["candidate_for_inference"] else "staged_needs_checkpoint_conversion_or_base_model",
        }
        report_path = args.output_dir / "package_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Report saved to: {report_path}")
        return 0
    except (RuntimeError, zipfile.BadZipFile, OSError) as exc:
        print(f"WANIMO PACKAGE ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
