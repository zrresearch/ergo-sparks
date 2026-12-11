#!/usr/bin/env python3
"""Merge ExLlamaV3 coop_autotune_v1.bin caches (16-byte header, 32-byte records: hash, tag, block_dim, num_sms,
concurrency, 2 reserved). Later records win inside a file, as in the loader; the FIRST file given wins across files.
  tune_merge.py OUT A.bin [B.bin ...]      (prints per-file record counts and any conflicting choices)
  tune_merge.py --show A.bin"""
import struct, sys

def read(p):
    b = open(p, "rb").read()
    assert b[:8] == b"EX3ATUNE", p
    fmt, rs = struct.unpack_from("<II", b, 8)
    assert fmt == 1 and rs >= 32, (p, fmt, rs)
    recs, off = {}, 16
    while off + rs <= len(b):
        if b[off:off + 8] == b"EX3ATUNE":  # embedded header from two concurrent first writers
            off += 16; continue
        r = struct.unpack_from("<QiiiiII", b, off)
        recs[r[0]] = r; off += rs
    return recs

if sys.argv[1] == "--show":
    for h, r in sorted(read(sys.argv[2]).items()):
        print(f"{h:016x} tag {r[1]} block {r[2]} sms {r[3]} conc {r[4]}")
    sys.exit()
out, srcs = sys.argv[1], sys.argv[2:]
merged = {}
for p in srcs:
    recs = read(p); new = conflict = 0
    for h, r in recs.items():
        if h not in merged:
            merged[h] = r; new += 1
        elif merged[h][1:5] != r[1:5]:
            conflict += 1
            print(f"  conflict {h:016x}: kept {merged[h][1:5]}, {p} has {r[1:5]}")
    print(f"{p}: {len(recs)} records, {new} new, {conflict} conflicting (kept earlier)")
with open(out, "wb") as f:
    f.write(b"EX3ATUNE" + struct.pack("<II", 1, 32))
    for h in sorted(merged):
        f.write(struct.pack("<QiiiiII", *merged[h]))
print(f"{out}: {len(merged)} records")
