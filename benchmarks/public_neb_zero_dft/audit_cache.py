"""Read-only archive integrity audit before training. No tensor deserialization."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def audit(root):
    manifest = (root / "manifest.json").read_bytes()
    rows = json.loads(manifest)
    if (
        sha256(manifest).hexdigest()
        != "414508751544514790fdfb308c2ac02eee790a190b6bd773297d877b3e762ddf"
    ):
        raise ValueError("Unexpected public dataset manifest")
    cache = root / "cache"
    expected = Counter(li=1681, fp=154, ca=19, oc=635)
    keys = sorted(row["key"] for row in rows)
    if Counter(k[:2] for k in keys) != expected or keys != sorted(
        p.stem for p in cache.glob("*.pt")
    ):
        raise ValueError("Missing, duplicate or unexpected bands")
    digest = sha256()
    size = 0
    for key in keys:
        path = cache / (key + ".pt")
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if not any(f.filename.endswith("/data.pkl") for f in entries) or archive.testzip():
                raise ValueError(f"Invalid torch archive: {key}")
            digest.update(key.encode())
            for item in entries:
                digest.update(f"{item.filename} {item.file_size} {item.CRC}\n".encode())
        size += path.stat().st_size
    return dict(
        bands=len(keys),
        counts=expected,
        bytes=size,
        manifest_sha256=sha256(manifest).hexdigest(),
        archive_index_sha256=digest.hexdigest(),
        all_member_crc32_verified=True,
    )


if __name__ == "__main__":
    result = audit(Path("."))
    Path("cache_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
