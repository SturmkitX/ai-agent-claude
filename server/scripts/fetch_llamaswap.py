"""Download the llama-swap binary into runtime/llama-swap/ and verify its checksum.

    python scripts/fetch_llamaswap.py              # newest release
    python scripts/fetch_llamaswap.py --tag v278
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import IS_WINDOWS, RUNTIME_DIR, DownloadError, download, exe  # noqa: E402
from scripts.fetch_llamacpp import extract, github_json  # noqa: E402

API = "https://api.github.com/repos/mostlygeek/llama-swap"
SWAP_DIR = RUNTIME_DIR / "llama-swap"


def swap_binary() -> Path:
    return exe(SWAP_DIR / "llama-swap")


def asset_suffix() -> str:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "amd64"
    if IS_WINDOWS:
        return f"_windows_{arch}.zip"
    osname = "darwin" if sys.platform == "darwin" else "freebsd" if "freebsd" in sys.platform else "linux"
    return f"_{osname}_{arch}.tar.gz"


def parse_checksums(text: str) -> dict[str, str]:
    """`<sha256>  <filename>` lines -> {filename: sha256}"""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", help="release tag, e.g. v278 (default: latest)")
    args = ap.parse_args(argv)

    import httpx
    rel = github_json(f"{API}/releases/tags/{args.tag}" if args.tag else f"{API}/releases/latest")
    suffix = asset_suffix()
    asset = next((a for a in rel["assets"] if a["name"].endswith(suffix)), None)
    sums_asset = next((a for a in rel["assets"] if a["name"].endswith("_checksums.txt")), None)
    if asset is None:
        raise SystemExit(f"llama-swap {rel['tag_name']} has no *{suffix} asset")

    digest = (asset.get("digest") or "").removeprefix("sha256:") or None
    if sums_asset:
        sums = parse_checksums(httpx.get(sums_asset["browser_download_url"],
                                         follow_redirects=True, timeout=30).text)
        listed = sums.get(asset["name"])
        if digest and listed and digest != listed:
            raise SystemExit(f"{asset['name']}: GitHub digest and checksums.txt disagree")
        digest = digest or listed
    if not digest:
        raise SystemExit(f"{asset['name']}: no published sha256, refusing to install")

    print(f"llama-swap {rel['tag_name']}: {asset['name']}")
    archive = RUNTIME_DIR / "downloads" / asset["name"]
    try:
        download(asset["browser_download_url"], archive, sha256=digest, size=asset["size"])
    except DownloadError as e:
        print(f"  ! {e}")
        return 1
    if SWAP_DIR.exists():
        shutil.rmtree(SWAP_DIR)
    extract(archive, SWAP_DIR)
    archive.unlink()
    if not swap_binary().is_file():
        found = next(SWAP_DIR.rglob(swap_binary().name), None)
        if found is None:
            raise SystemExit("llama-swap binary not found in the archive")
        shutil.move(str(found), str(swap_binary()))
    if not IS_WINDOWS:
        swap_binary().chmod(0o755)
    (SWAP_DIR / "VERSION.json").write_text(json.dumps({"tag": rel["tag_name"], "sha256": digest}, indent=2))
    print(f"installed {swap_binary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
