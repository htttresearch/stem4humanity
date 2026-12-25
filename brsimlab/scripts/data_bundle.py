#!/usr/bin/env python3
"""Pack and unpack verified BR-SimLab empirical data bundles (pure Python stdlib).

Maintainer usage (create release archive):
    python3 brsimlab/scripts/data_bundle.py pack --out-dir ./work/brsimlab_releases --version 0.2.3

Participant usage (download/extract with strict SHA-256 verification):
    python3 brsimlab/scripts/data_bundle.py unpack \
        --source brsimlab-data-v0.2.3.tar.gz \
        --sha256 brsimlab-data-v0.2.3.sha256 \
        --dest ./work
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_REL_FILES: tuple[str, ...] = (
    "brsimlab_data/energy_warehouse.sqlite",
    "brsimlab_data/load_profiles_ons_2026.json",
    "agroeconsim/data/warehouse.sqlite",
    "agroeconsim/data/config/canonical_geography.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_work_root() -> Path:
    repo = Path(__file__).resolve().parents[2]
    return (repo / "work") if (repo / "work").exists() else (repo.parent / "work")


def cmd_pack(args: argparse.Namespace) -> int:
    work_root = Path(args.work_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    version = str(args.version).lstrip("v")
    archive_name = f"brsimlab-data-v{version}.tar.gz"
    archive_path = out_dir / archive_name
    sha_path = out_dir / f"brsimlab-data-v{version}.sha256"

    repo_root = Path(__file__).resolve().parents[2]
    fallbacks = {
        "brsimlab_data/load_profiles_ons_2026.json": (
            repo_root / "algofinder/algofinder/data/instances/load_profiles_ons_2026.json",
            repo_root.parent / "algofinder/algofinder/data/instances/load_profiles_ons_2026.json",
        ),
    }

    files_meta = {}
    resolved_src: dict[str, Path] = {}
    for rel in REQUIRED_REL_FILES:
        src = work_root / rel
        if not src.is_file():
            for alt in fallbacks.get(rel, ()):
                if alt.is_file():
                    src = alt
                    break
        if not src.is_file():
            raise FileNotFoundError(f"Required empirical data file missing: {src}")
        resolved_src[rel] = src
        files_meta[rel] = {"sha256": sha256_file(src), "bytes": src.stat().st_size}

    manifest = {
        "schema": 1,
        "bundle_version": version,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_meta,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    with tarfile.open(archive_path, "w:gz", compresslevel=6) as tf:
        info = tarfile.TarInfo("bundle_manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        for rel in REQUIRED_REL_FILES:
            tf.add(resolved_src[rel], arcname=rel)

    digest = sha256_file(archive_path)
    sha_path.write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
    print(json.dumps({
        "archive": str(archive_path),
        "bytes": archive_path.stat().st_size,
        "sha256": digest,
        "sha256_file": str(sha_path),
        "files": files_meta,
    }, indent=2))
    return 0


def _parse_expected_sha(raw: str) -> str:
    if raw.startswith(("https://", "http://")):
        req = urllib.request.Request(raw, headers={"User-Agent": "BR-SimLab/0.2.3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            token = resp.read(4096).decode("utf-8", errors="replace").strip().split()[0]
    else:
        p = Path(raw)
        if p.is_file():
            token = p.read_text(encoding="utf-8").strip().split()[0]
        else:
            token = raw.strip().split()[0]
    if len(token) != 64 or any(c not in "0123456789abcdefABCDEF" for c in token):
        raise ValueError(f"Invalid SHA-256 digest, file, or URL: {raw!r}")
    return token.lower()


def cmd_unpack(args: argparse.Namespace) -> int:
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    source = str(args.source)
    expected_sha = _parse_expected_sha(args.sha256) if args.sha256 else None

    with tempfile.TemporaryDirectory(prefix="brsimlab-bundle-") as tmp:
        if source.startswith(("https://", "http://")):
            archive_path = Path(tmp) / "bundle.tar.gz"
            req = urllib.request.Request(source, headers={"User-Agent": "BR-SimLab/0.2.3"})
            with urllib.request.urlopen(req, timeout=120) as resp, archive_path.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
        else:
            archive_path = Path(source).resolve()
            if not archive_path.is_file():
                raise FileNotFoundError(f"Bundle archive not found: {archive_path}")

        actual_sha = sha256_file(archive_path)
        if expected_sha is not None and actual_sha != expected_sha:
            raise ValueError(f"Bundle SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

        with tarfile.open(archive_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise ValueError(f"Unsafe tar member rejected: {m.name!r}")
                target = (dest / m.name).resolve()
                if not target.is_relative_to(dest):
                    raise ValueError(f"Tar path traversal rejected: {m.name!r}")
            for m in members:
                if m.isfile():
                    target = (dest / m.name).resolve()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        continue
                    with src_f, target.open("wb") as out_f:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            out_f.write(chunk)

    manifest_path = dest / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Extracted bundle is missing bundle_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = {}
    for rel, meta in manifest["files"].items():
        fp = (dest / rel).resolve()
        if not fp.is_file():
            raise FileNotFoundError(f"Missing extracted file: {fp}")
        got = sha256_file(fp)
        if got != meta["sha256"]:
            raise ValueError(f"Inner SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {got}")
        verified[rel] = got

    print(json.dumps({
        "dest": str(dest),
        "bundle_sha256": actual_sha,
        "bundle_version": manifest.get("bundle_version"),
        "verified_files": verified,
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack or unpack verified BR-SimLab empirical data bundles.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Create compressed tar.gz data bundle + SHA-256 file.")
    p_pack.add_argument("--work-root", type=Path, default=_default_work_root())
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument("--version", default="0.2.3")

    p_unpack = sub.add_parser("unpack", help="Download/extract and verify SHA-256 of a data bundle.")
    p_unpack.add_argument("--source", required=True, help="Local path or HTTPS URL to brsimlab-data-*.tar.gz")
    p_unpack.add_argument("--sha256", default=None, help="Expected SHA-256 hex digest, .sha256 file path, or HTTPS URL")
    p_unpack.add_argument("--dest", type=Path, required=True, help="Destination work/ directory")

    args = parser.parse_args()
    return cmd_pack(args) if args.cmd == "pack" else cmd_unpack(args)


if __name__ == "__main__":
    raise SystemExit(main())
