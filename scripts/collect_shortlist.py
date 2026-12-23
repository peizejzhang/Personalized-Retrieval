"""Import only complete verified results matching the original retrieval replay."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def collect(source, output):
    if not (source / "verified").read_text().strip():
        raise ValueError("Missing verification job ID")
    for name, count in [("per_user.csv", 60), ("summary.csv", 6)]:
        with (source / name).open() as f, (output / name).open() as g:
            new, old = list(csv.DictReader(f)), list(csv.DictReader(g))
        if len(new) != count or len(old) != count:
            raise ValueError(name)
        for a, b in zip(new, old):
            if not 0 <= float(a["accuracy"]) <= 1:
                raise ValueError(a)
            if any(a[key] != value for key, value in b.items() if value):
                raise ValueError((a, b))
    for name in ("per_user.csv", "summary.csv"):
        tmp = output / (name + ".tmp")
        tmp.write_bytes((source / name).read_bytes())
        tmp.replace(output / name)
    print((output / "summary.csv").read_text())


if __name__ == "__main__":
    collect(Path(sys.argv[1]), ROOT / "analysis/shortlist")
