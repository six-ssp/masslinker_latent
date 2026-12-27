"""Resumable MSV000092213 FTPS transfer and per-file C++ readback.

Only the two positive RP directories and separate HILIC directory are eligible.
The original study listing, reader, and previous stop receipt are local inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from ftplib import FTP_TLS, all_errors
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import ssl
import sys
from threading import local
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masslinker_latent.fm.evaluation.spain_intake import (
    EXTRACTS, INVENTORY, HALT, RAG, digest, pin, put, require,
)
from masslinker_latent.fm.evaluation.mzdata_intake import convert_mzdata


def read(path):
    return json.loads(path.read_bytes())


def candidates(rows):
    selected = {}
    for q in rows:
        if q["collection"] != "raw":
            continue
        path = q["file_descriptor"]
        parts = path.split("/")
        require(parts[0] == "f.MSV000092213" and not any(x in path for x in ("\r", "\n", "\0", ".."))
                and parts[-1] == q["name"], "invalid remote filename")
        if parts[-3] not in EXTRACTS and parts[-3].upper() != "HILIC":
            require("NEGATIVE" in parts[-3].upper(), "unknown method")
            continue
        key = sha256(path.encode()).hexdigest()
        require(key not in selected, "duplicate locator")
        selected[key] = ("/v05/"+path[2:], int(q["size"]))
    return selected


def download(ftp, remote, n, path):
    ftp.voidcmd("TYPE I")
    require(ftp.size(remote) == n, "remote size changed")
    start = time.monotonic()
    temp = path.with_suffix(".part")
    checksum, size, head, tail = sha256(), 0, b"", b""
    with ftp.transfercmd("RETR "+remote) as sock:
        sock.settimeout(100)
        with temp.open("wb") as out:
            while chunk := sock.recv(262144):
                size += len(chunk)
                require(size <= n, "overlong object")
                if len(head) < 16384:
                    head = (head + chunk)[:16384]
                    if len(head) == 16384:
                        require(b"<mzData " in head[:1500], "unexpected file type")
                        if not re.search(rb'value="positive"', head, re.I):
                            require(re.search(rb'value="negative"', head, re.I), "unknown polarity")
                            put(path.with_suffix(".mode"), dict(negative=True, head=sha256(head).hexdigest()))
                            return False
                checksum.update(chunk)
                out.write(chunk)
                tail = (tail + chunk)[-800:]
            out.flush()
            os.fsync(out.fileno())
        sock.unwrap()
    ftp.voidresp()
    require(size == n and tail.rstrip().endswith(b"</mzData>"), "incomplete mzData")
    pin(temp, checksum.hexdigest())
    temp.chmod(0o400)
    temp.replace(path)
    put(path.with_suffix(".json"), dict(sha256=checksum.hexdigest(), size=n,
                                       seconds=round(time.monotonic()-start, 2)))
    return True


def convert(raw, dst, meta, reader):
    def observe(t, _mz, _intensity):
        times.append(t)

    times = []
    row = convert_mzdata(raw, dst, expected_size=meta["size"],
                         expected_sha256=meta["sha256"], reader=reader, on_scan=observe)
    row.update(t_begin=times[0], t_end=times[-1])
    dst.chmod(0o400)
    put(dst.with_suffix(".json"), row)
    return row


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--reader-sha", required=True)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = ap.parse_args()
    d = args.root.resolve(strict=True)
    locks = [(d/file).open("a") for file in ("get.lock", "decode.lock")]
    for lock in locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pin(d/"rag/denied.json", RAG)
    pin(d/"private/halt.json", HALT)
    require(not (d/"private/intake.json").exists(), "intake already sealed")
    prior = read(d/"private/halt.json")["files"]
    listing = d.parent/"m5_candidates_v1/massive/files_MSV000092213.json"
    pin(listing, INVENTORY)
    pin(d/"compare", args.reader_sha)
    wanted = candidates(read(listing))
    require(len(wanted) == 332 and len(prior) == 23 and set(prior) <= set(wanted), "archive mismatch")
    ctx, sessions = local(), []

    def one(key):
        remote, size = wanted[key]
        raw = d/"private/raw"/(key+".xml")
        dst = d/"private/decoded"/(key+".mzML")
        if raw.with_suffix(".mode").exists():
            return 0
        if not raw.with_suffix(".json").exists():
            require(key not in prior, "missing previous download")
            for attempt in range(7):
                try:
                    if not getattr(ctx, "ftp", None):
                        ctx.ftp = FTP_TLS("massive-ftp.ucsd.edu", timeout=35,
                                          context=ssl.create_default_context())
                        sessions.append(ctx.ftp)
                        ctx.ftp.login()
                        ctx.ftp.prot_p()
                    if not download(ctx.ftp, remote, size, raw):
                        ctx.ftp.close()
                        ctx.ftp = None
                        return 0
                    break
                except all_errors:
                    if getattr(ctx, "ftp", None):
                        ctx.ftp.close()
                        ctx.ftp = None
                    if attempt == 6:
                        raise RuntimeError("FTPS failed after backoff") from None
                    time.sleep(min(180, 10*2**attempt))
        meta = read(raw.with_suffix(".json"))
        require(raw.stat().st_size == size == meta["size"], "size mismatch")
        pin(raw, meta["sha256"])
        rec = dst.with_suffix(".json")
        checked = read(rec) if rec.exists() else convert(raw, dst, meta, d/"compare")
        require(checked["cpp_checked"] and checked["bytes"] == size and
                checked["sha256"] == meta["sha256"], "readback failed")
        pin(dst, checked["mzml_sha256"])
        if key in prior:
            require(prior[key] == [meta["sha256"], checked["mzml_sha256"], checked["scans"]],
                    "old verified input changed")
        return checked["scans"]

    def pending(k):
        return not (d/"private/decoded"/(k+".json")).exists()

    order = sorted(wanted, key=lambda k: (pending(k), -wanted[k][1], k))
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            scans = []
            for n, value in enumerate(pool.map(one, order), 1):
                scans.append(value)
                if n % 10 == 0:
                    print("audited", n, flush=True)
    finally:
        for ftp in sessions:
            ftp.close()
    pin(d/"compare", args.reader_sha)
    print("transfer", put(d/"private/transfer.json", dict(
        listed=len(scans), verified=sum(x > 0 for x in scans), negative=scans.count(0),
        total_scans=sum(scans), prior=HALT, reader=args.reader_sha, source=digest(__file__),
        archive=INVENTORY, full_bytes=sum(n for _, n in wanted.values()) if all(scans) else None)))


if __name__ == "__main__":
    main()
