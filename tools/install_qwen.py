#!/usr/bin/env python3
"""Explicitly download and verify the optional Qwen3-VL-8B local model."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tarfile
from pathlib import Path
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
QWEN_ROOT = ROOT / "models" / "qwen"
MODEL_DIR = QWEN_ROOT / "Qwen3-VL-8B-Instruct"
RUNTIME_DIR = QWEN_ROOT / "runtime"
RUNTIME_RELATIVE_PATH = Path("runtime/llama-b12977/llama-server")
LEGACY_RUNTIME_RELATIVE_PATH = Path("Qwen3-VL-4B-Instruct/runtime/llama-b12977/llama-server")

MODEL_REVISION = "f982a07559d4a2f6c8744d840bf6fccab30eea96"
MODEL_BASE = f"https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/{MODEL_REVISION}/"
MODEL_FILES = (
    ("Qwen3VL-8B-Instruct-Q4_K_M.gguf", 5_027_784_800,
     "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
    ("mmproj-Qwen3VL-8B-Instruct-F16.gguf", 1_159_029_824,
     "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38"),
    ("README.model.md", 7_851,
     "6017026aa3f34f73ecff79aba398fd2c797baa99804e2e16f8b2ee2818a84078"),
)
RUNTIME_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-vulkan-x64.tar.gz"
RUNTIME_SIZE = 36_505_403
RUNTIME_SHA256 = "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a"
RUNTIME_BINARY_SHA256 = "fda6b60b616156b6a8c8b1c151de6388121932b241bbd18f47e2fcfdbd9de141"
CHUNK_SIZE = 4 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_valid(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def runtime_from_manifest(manifest: dict) -> Path:
    relative = Path(manifest["runtime_path"])
    if relative.parts and relative.parts[0] == "modelos_locales":
        relative = Path(*relative.parts[1:])
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("Unsafe runtime path in Qwen manifest.")
    return QWEN_ROOT / relative


def find_verified_runtime() -> Path | None:
    for relative in (RUNTIME_RELATIVE_PATH, LEGACY_RUNTIME_RELATIVE_PATH):
        path = QWEN_ROOT / relative
        if is_valid(path, path.stat().st_size if path.is_file() else -1, RUNTIME_BINARY_SHA256):
            return path
    return None


def missing_download_bytes(destination: Path, size: int) -> int:
    partial = destination.with_name(destination.name + ".partial")
    current = partial.stat().st_size if partial.is_file() else 0
    return size - current if 0 <= current < size else size


def download_verified(name: str, url: str, destination: Path, size: int, expected: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if is_valid(destination, size, expected):
        print(f"Already verified: {name}", flush=True)
        return destination

    partial = destination.with_name(destination.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= size:
        partial.unlink()
        offset = 0
    headers = {"User-Agent": "Deslinde-Qwen-installer/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Download failed for {name}: HTTP {error.code}") from None

    status = getattr(response, "status", response.getcode())
    content_range = response.headers.get("Content-Range", "")
    append = offset > 0 and status == 206 and content_range.startswith(f"bytes {offset}-")
    if offset and not append:
        # Some mirrors ignore Range; their response starts at byte zero.
        offset = 0
    mode = "ab" if append else "wb"
    written = offset
    next_progress = ((written // (256 * 1024 * 1024)) + 1) * (256 * 1024 * 1024)
    try:
        with response, partial.open(mode) as output:
            while chunk := response.read(CHUNK_SIZE):
                output.write(chunk)
                written += len(chunk)
                if written >= next_progress:
                    print(f"{name}: {written / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
                    next_progress = ((written // (256 * 1024 * 1024)) + 1) * (256 * 1024 * 1024)
    except Exception:
        print(f"Interrupted; rerun to resume {name}.", flush=True)
        raise

    actual_size = partial.stat().st_size
    actual_hash = sha256(partial)
    if actual_size != size or actual_hash != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Size or SHA-256 mismatch for {name}; rejected the downloaded file.")
    partial.replace(destination)
    print(f"Verified: {name}", flush=True)
    return destination


def verify_install() -> dict:
    manifest_path = MODEL_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Qwen is not installed. Run: python3 tools/install_qwen.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("Installed Qwen revision does not match this pinned installer.")
    for record in manifest.get("files", []):
        path = MODEL_DIR / record["name"]
        if not is_valid(path, int(record["bytes"]), record["sha256"]):
            raise RuntimeError(f"Missing or modified Qwen file: {path}")
    runtime_binary = runtime_from_manifest(manifest)
    if not is_valid(runtime_binary, runtime_binary.stat().st_size if runtime_binary.is_file() else -1,
                    RUNTIME_BINARY_SHA256):
        raise RuntimeError(f"Missing or modified llama.cpp runtime: {runtime_binary}")
    return manifest


def install() -> dict:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("This bundled runtime installer currently supports Linux x86_64 with Vulkan.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = QWEN_ROOT / ".downloads" / "llama-runtime.tar.gz"
    pending = sum(missing_download_bytes(MODEL_DIR / name, size)
                  for name, size, digest in MODEL_FILES
                  if not is_valid(MODEL_DIR / name, size, digest))
    runtime_binary = find_verified_runtime()
    if runtime_binary is None:
        pending += missing_download_bytes(archive_path, RUNTIME_SIZE)
    free = shutil.disk_usage(MODEL_DIR).free
    if free < pending + 128 * 1024 * 1024:
        raise RuntimeError(f"Not enough free disk space: need about {(pending + 128*1024*1024)/1e9:.1f} GB; "
                           f"available {(free)/1e9:.1f} GB.")

    print("Installing optional Qwen3-VL-8B-Instruct Q4_K_M.", flush=True)
    print("Model files total about 6.19 GB; a compatible llama.cpp runtime is also required.", flush=True)
    records = []
    for name, size, digest in MODEL_FILES:
        path = download_verified(name, MODEL_BASE + ("README.md" if name == "README.model.md" else name),
                                 MODEL_DIR / name, size, digest)
        records.append({"name": name, "bytes": size, "sha256": digest,
                        "url": MODEL_BASE + ("README.md" if name == "README.model.md" else name)})

    runtime_binary = find_verified_runtime()
    if runtime_binary is None:
        download_verified("llama.cpp Vulkan runtime", RUNTIME_URL, archive_path, RUNTIME_SIZE, RUNTIME_SHA256)
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = archive.getmembers()
            if any(Path(member.name).is_absolute() or ".." in Path(member.name).parts
                   or not Path(member.name).parts[0] == "llama-b12977" for member in members):
                raise RuntimeError("Unexpected path in the verified llama.cpp archive.")
            archive.extractall(RUNTIME_DIR, filter="data")
        runtime_binary = QWEN_ROOT / RUNTIME_RELATIVE_PATH
        if not is_valid(runtime_binary, runtime_binary.stat().st_size if runtime_binary.is_file() else -1,
                        RUNTIME_BINARY_SHA256):
            raise RuntimeError("Extracted llama-server did not match its pinned SHA-256.")
        archive_path.unlink(missing_ok=True)
    assert runtime_binary is not None

    manifest = {
        "model": "Qwen3-VL-8B-Instruct",
        "model_revision": MODEL_REVISION,
        "quantization": "Q4_K_M",
        "projector": "F16",
        "runtime": "llama.cpp b12977 Ubuntu Vulkan x86_64",
        "runtime_path": runtime_binary.relative_to(QWEN_ROOT).as_posix(),
        "runtime_binary_sha256": RUNTIME_BINARY_SHA256,
        "files": records,
    }
    manifest_path = MODEL_DIR / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.partial")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return verify_install()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify an installed model without downloading files.")
    args = parser.parse_args()
    manifest = verify_install() if args.check else install()
    print(f"Qwen ready: {MODEL_DIR}")
    print(f"Pinned revision: {manifest['model_revision']}")
    print("Enable it with: .venv/bin/python review.py --input /path/to/paper-folder --output output/qwen-review --agent qwen")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, tarfile.TarError) as error:
        raise SystemExit(f"Qwen installer error: {error}") from None
