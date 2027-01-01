#!/usr/bin/env python3
"""Checks an Aletheia discovery record. Needs only Python 3, no other software and no internet.

    python verify_record.py record.jsonl [SEAL CODE]

How the record is built, so that you can also check it with your own tools:
  * one entry per line: a SHA-256 fingerprint, a tab, then the entry itself as JSON text (UTF-8);
  * the fingerprint is the SHA-256 of exactly that JSON text;
  * every entry holds the fingerprint of the entry before it ("prev") and its own number ("no").
So an entry cannot be changed, removed, added in between or moved without breaking every fingerprint after it.
The seal code is the start of the last fingerprint. A seal code that somebody else received on a certain day proves that
everything up to that entry existed on that day. Without one, the times are those of the computer's own clock.
Cutting off the newest entries leaves the rest intact, so only an earlier seal code shows that: give it as the second word.
"""
import hashlib
import json
import sys
from pathlib import Path

START = "0" * 64


def seal_code(fingerprint):
    """'3fa4c1...' -> '3FA4-C17B-90DE-5521' (the first 16 characters)."""
    f = fingerprint[:16].upper()
    return "-".join(f[i:i + 4] for i in range(0, 16, 4))


def check(path):
    """(entries, problems): entries as dicts with their fingerprint under 'hash'; problems as plain sentences."""
    entries, problems, prev, no = [], [], START, 0
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return [], []
    for n, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        fp, _tab, body = line.partition(b"\t")
        fp = fp.decode("ascii", "replace")
        try:
            e = json.loads(body.decode("utf-8"))
            no_, prev_ = int(e["no"]), str(e["prev"])
        except Exception:
            problems.append(f"Line {n} cannot be read (damaged or cut off)")
            continue
        if hashlib.sha256(body).hexdigest() != fp:
            problems.append(f"Entry {no_} was changed after it was written")
        if prev_ != prev or no_ != no + 1:
            problems.append(f"Entry {no_} does not follow entry {no}: something was removed, added or moved")
        prev, no = fp, no_
        entries.append(dict(e, hash=fp))
    return entries, problems


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    entries, problems = check(argv[0])
    if not entries:
        print("No entries found in", argv[0])
        return 2
    print(f"{len(entries)} entries, {entries[0]['utc']} to {entries[-1]['utc']}")
    for p in problems:
        print("PROBLEM:", p)
    ok = not problems
    if len(argv) > 1:
        want = argv[1].replace("-", "").upper()
        hit = next((e for e in entries if len(want) >= 16 and e["hash"].upper().startswith(want)), None)
        ok = ok and hit is not None
        print(f"Seal {argv[1]}: belongs to entry {hit['no']}, written {hit['utc']}" if hit else f"PROBLEM: no entry has the seal {argv[1]}")
    print("INTACT: every entry is as it was written" if ok else "NOT INTACT")
    print("Seal code now:", seal_code(entries[-1]["hash"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
