"""Private local catalog for FM2. Never follow symlinks or look for outcomes."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import sqlite3

from masslinker_latent.fm2.workers import validate

EXT = re.compile(
    r"\.(mzml|mzxml|raw|wiff|wiff\.scan|mzdata|mzdata\.xml|d|zip|tar|tgz|7z|rar|cdf|baf|tdf|mz5|mzmlb)"
    r"(\.(?:bz2|gz|xz|zst|zstd|lz4|zip|tgz))?$", re.I)
SKIP = frozenset((".git", "__pycache__", "node_modules", ".cache", ".config", "venvs", ".codex",
                  "snap", "local", "fm2_corpus_v1"))
EARLY = {"MTBLS7776", "MTBLS2319", "MTBLS2542", "MTBLS354", "MTBLS6039"}
ADDITIONAL = re.compile(
    r"^data/audit/(ST(?:000292|000552|000919|001849|004826|005390)_(?:full|pilot)"
    r"|ST001814_cohort_conversion_20261025_v2|MSV000093325_raw_fingerprint)")


def walk(root, db):
    todo = [root]
    counts = Counter()
    while todo:
        with os.scandir(todo.pop()) as entries:
            for e in entries:
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name in SKIP:
                        continue
                    todo.append(e.path)
                counts["inspected"] += 1
                m = EXT.search(e.name)
                if m:
                    counts["matches"] += 1
                    db.execute("insert or ignore into files values (?,?,?)",
                               (e.path, m.group(0).lower(), e.stat(follow_symlinks=False).st_size))
    return counts


def write(rows, path):
    with path.open("x") as f:
        for row in rows:
            validate(row)
            print(json.dumps(row), file=f)


def candidates(db, root):
    """Nomination for staging only. Never treat the discovery queue as an allowlist."""
    direct = {}
    for name in ("manifest_MTBLS7776.csv", "manifest_L1_new.csv", "manifest_pilot.csv"):
        with (Path("data")/name).open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["study_id"] not in EARLY:
                    continue
                path = "data/"+row["raw_path"].split("/data/")[-1]
                direct[path] = dict(path=path, study=row["study_id"], polarity=row["polarity"])
    extra, early = [], []
    prefix = str(Path("data").resolve())+"/"
    for p, size in db.execute("select path,size from files where kind in ('.mzml','.mzxml') order by path"):
        if not p.startswith(prefix):
            continue
        path = "data/"+p[len(prefix):]
        parts = path.split("/")
        if ADDITIONAL.match(path):
            direct[path] = dict(path=path, polarity="auto", study=parts[2].split("_")[0])
        elif (path.startswith("data/native_sources_20261017/") or
              path.startswith("data/audit/quality_expansion_remaining_20261030_v1/")):
            study = re.search(r"(?:MTBLS|ST|MSV)\d+", path)[0]
            extra.append(dict(path=path, polarity="auto", study=study))
        elif len(parts) == 4 and parts[1] in ("full_mzml", "l1_mzml", "pilot_mzml") and parts[2] in EARLY:
            early.append(dict(path=path, size=size, study=parts[2]))
    write(direct.values(), root/"jobs.jsonl")
    write(extra, root/"more.jsonl")
    (root/"early.json").write_text(json.dumps(early))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scan", type=Path, nargs="+")
    p.add_argument("--catalog", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if bool(args.scan) == bool(args.catalog):
        p.error("use either an existing catalog or explicit authorized scan roots")
    if args.scan:
        db = sqlite3.connect(args.root/"local.sqlite")
        db.execute("create table files(path text primary key, kind text, size integer)")
        for src in args.scan:
            print(dict(walk(src.resolve(), db)))
        db.commit()
    else:
        db = sqlite3.connect(args.catalog.resolve().as_uri()+"?mode=ro", uri=True)
    print(db.execute("select kind,count(*),sum(size) from files group by kind").fetchall())
    candidates(db, args.root)
    db.close()


if __name__ == "__main__":
    main()
