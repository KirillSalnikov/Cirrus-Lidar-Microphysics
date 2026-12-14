"""Build an isolated CPU MBS-fast for highly subdivided non-convex particles.

Only the working storage of PolygonArray changes. The stock implementation
can require more than MAX_POLYGON_NUM intermediate projected polygons even
when every mesh fits MAX_FACET_NUM. Never omit or simplify a failed crystal.
"""

import argparse
from pathlib import Path
import shutil
import subprocess

from cirrus.worker import BUILD


def growable_storage(source):
    """Update only a recognized PolygonArray in a disposable local source copy."""
    before, match, tail = source.partition("class PolygonArray")
    if not match or "Polygon arr[MAX_POLYGON_NUM];" not in tail:
        raise ValueError("This MBS-fast version does not use the expected fixed PolygonArray")
    if tail.count("arr[size++] = p;") != 1:
        raise ValueError("Unsupported PolygonArray::Push implementation")
    tail = tail.replace("Polygon arr[MAX_POLYGON_NUM];", "std::vector<Polygon> arr;", 1)
    # Pop returns a reference, so retain storage and reset only the logical size.
    # Bound memory per workspace and abort explicitly if that bound is reached.
    tail = tail.replace(
        "arr[size++] = p;",
        """if (size >= 262144) throw std::length_error("Too many projected polygons in MBS-fast");
        if (p.nVertices < 0 || p.nVertices > MAX_VERTEX_NUM) throw std::length_error("Invalid polygon");
        if (size == arr.size()) arr.emplace_back();
        arr[size++] = p;""",
        1,
    )
    header = '#include "geometry_lib.h"'
    if header not in before:
        raise ValueError("Unsupported Polygon.h includes")
    return (
        before.replace(header, header + "\n#include <vector>\n#include <stdexcept>", 1)
        + match
        + tail
    )


def prepare(root, dest):
    """The original solver sources, objects and executables remain untouched."""
    header = Path("src/geometry/Polygon.h")
    modified = growable_storage((root / header).read_text())
    if dest.exists() or dest.resolve().is_relative_to((root / "src").resolve()):
        raise ValueError("Specify a new build directory outside the source tree")
    dest.mkdir(parents=True)
    for name in ("Makefile", "scripts/detect_arch_flags.sh", "LICENSE"):
        (dest / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / name, dest / name)
    shutil.copytree(root / "src", dest / "src", ignore=shutil.ignore_patterns("*.o", "*.d"))
    (dest / header).write_text(modified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local MBS-fast source tree")
    parser.add_argument("--out", type=Path, default=BUILD / "column-mbs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Choose a positive number of build jobs")
    try:
        prepare(args.root, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    subprocess.run(["make", "-j", str(args.jobs), "all"], cwd=args.out, check=True)
    print("MBS_FAST_BIN", (args.out / "bin/mbs_po").resolve())


if __name__ == "__main__":
    main()
