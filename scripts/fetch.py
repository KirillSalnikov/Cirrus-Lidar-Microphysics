"""Fetch the fixed satellite and aircraft sample. No credentials required."""

import hashlib
import json
import zipfile
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"


def checked(path, expected, method="md5"):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, method).hexdigest() == expected


def partial(url, start, end):
    req = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urlopen(req, timeout=90) as r:
        if r.status != 206 or not r.headers["Content-Range"].startswith(
            f"bytes {start}-{end - 1}/"
        ):
            raise OSError("Zenodo did not serve the requested ZIP range")
        data = r.read()
        if len(data) != end - start:
            raise OSError("Short ZIP range")
        return data


def earthcare(meta):
    # Read the central directory first, then download only the necessary ZIP members.
    entries = meta["entries"]
    missing = [
        k for k, m in entries.items() if not checked(RAW / m["output"], m["sha256"], "sha256")
    ]
    if not missing:
        return
    size, url = meta["size"], meta["url"]
    with TemporaryFile() as f:
        f.seek(size - 65536)
        f.write(partial(url, size - 65536, size))
        with zipfile.ZipFile(f) as z:
            files = z.infolist()
            for item, following in pairwise(files):
                if item.filename not in missing:
                    continue
                m = entries[item.filename]
                out = RAW / m["output"]
                print("Downloading", out.name, flush=True)
                f.seek(item.header_offset)
                f.write(partial(url, item.header_offset, following.header_offset))
                data = z.read(item)
                if hashlib.sha256(data).hexdigest() != m["sha256"]:
                    raise OSError(f"Checksum failed for {item.filename}")
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_bytes(data)


def main():
    RAW.mkdir(exist_ok=True)
    for m in json.loads((DATA / "sources.json").read_text()):
        if "entries" in m:
            earthcare(m)
            continue
        out = RAW / m["file"]
        if checked(out, m["md5"]):
            continue
        print("Downloading", out.name, flush=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with urlopen(m["url"], timeout=90) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if not checked(tmp, m["md5"]):
            raise OSError(f"Checksum failed for {out.name}")
        tmp.replace(out)
    print("All checksums OK")


if __name__ == "__main__":
    main()
