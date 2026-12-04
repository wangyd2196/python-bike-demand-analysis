"""Retrieve the authentic UCI archive and verify its pinned SHA-256.

The main analysis calls fetch_archive() when the default input is missing.
For an explicit check or refresh: python download_data.py [--force].
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip"
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
RAW = Path(__file__).resolve().parent / "data" / "raw"
MEMBERS = ("hour.csv", "day.csv", "Readme.txt")
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024


class DataDownloadError(RuntimeError):
    """The authoritative archive could not be retrieved or verified."""


def _validated_members(payload: bytes) -> dict[str, bytes]:
    """Validate archive integrity before exposing any data to the analysis."""
    actual = hashlib.sha256(payload).hexdigest()
    if actual != SHA256:
        raise DataDownloadError(
            f"UCI ZIP SHA-256不匹配：{actual}；预期为{SHA256}。原有数据未被替换。"
        )
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            # Read only known flat members, never extract arbitrary ZIP paths.
            return {name: archive.read(name) for name in MEMBERS}
    except (zipfile.BadZipFile, KeyError, RuntimeError) as exc:
        raise DataDownloadError("已验证压缩包未包含完整的UCI发布文件。") from exc


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace one file only after the complete new content has been written."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(content)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def fetch_archive(force: bool = False) -> Path:
    """Verify a bundled archive or download UCI's original; return raw-data path.

    Existing original retrieval dates are preserved. A verification timestamp
    does not claim that a local file was newly downloaded from the internet.
    """
    archive_path = RAW / "bike_sharing.zip"
    downloaded = force or not archive_path.is_file()
    if downloaded:
        request = urllib.request.Request(URL, headers={"User-Agent": "Python-Course-Research/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read(MAX_DOWNLOAD_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DataDownloadError("UCI官方下载失败。请检查网络连接，或保留项目附带的原始ZIP后重试。") from exc
        if len(payload) > MAX_DOWNLOAD_BYTES:
            raise DataDownloadError("下载内容超出原始数据包的预期大小，未替换现有数据。")
    else:
        payload = archive_path.read_bytes()
    contents = _validated_members(payload)

    # All archive checks finish before the project data are written.
    RAW.mkdir(parents=True, exist_ok=True)
    _atomic_write(archive_path, payload)
    for name, content in contents.items():
        _atomic_write(RAW / name, content)

    provenance_path = RAW / "provenance.json"
    previous = {}
    if provenance_path.is_file():
        try:
            loaded = json.loads(provenance_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("sha256") == SHA256:
                previous = loaded
        except (OSError, json.JSONDecodeError):
            previous = {}
    timestamp = datetime.now(timezone.utc).isoformat()
    provenance = previous | {
        "source_url": URL,
        "source_page": SOURCE_PAGE,
        "doi": "10.24432/C5W894",
        "license": "CC BY 4.0",
        "sha256": SHA256,
        "bytes": len(payload),
        "files": {"bike_sharing.zip": SHA256} | {
            name: hashlib.sha256(content).hexdigest() for name, content in contents.items()
        },
        "last_verified_at_utc": timestamp,
    }
    if downloaded:
        provenance["last_downloaded_at_utc"] = timestamp
    _atomic_write(provenance_path, (json.dumps(provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"UCI原始ZIP验证通过：{SHA256}；已还原{len(contents)}个发布文件。")
    return RAW


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="从UCI重新下载并核验固定SHA-256")
    args = parser.parse_args()
    try:
        fetch_archive(force=args.force)
    except (DataDownloadError, OSError) as exc:
        parser.exit(1, f"数据获取失败：{exc}\n")


if __name__ == "__main__":
    main()
