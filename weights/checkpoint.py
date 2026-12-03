#!/usr/bin/env python3
"""Verify / re-hash a london-fog-0.1 WeightCheckpointArtifact (SHA-256 over canonical JSON
with integrity.content_hash set to null). Usage:
  checkpoint.py verify FILE
  checkpoint.py rehash FILE [-o OUT]
"""
import argparse, copy, hashlib, json, sys

def canonical(obj) -> str:
    # Matches RFC 8785 for this file's data (sorted keys, no whitespace, UTF-8).
    # Caveat: full JCS number formatting is not implemented; fine for simple floats.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def compute_hash(doc) -> str:
    d = copy.deepcopy(doc)
    d["integrity"]["content_hash"] = None
    return hashlib.sha256(canonical(d).encode("utf-8")).hexdigest()

def count_params(doc) -> int:
    n = 0
    for v in doc["weights"].values():
        stack = [v]
        while stack:
            x = stack.pop()
            if isinstance(x, list): stack.extend(x)
            else: n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "rehash"])
    ap.add_argument("file")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    doc = json.load(open(a.file))
    if a.cmd == "verify":
        got, want = compute_hash(doc), doc["integrity"]["content_hash"]
        pc, claimed = count_params(doc), doc["metadata"].get("parameter_count")
        print(f"hash:   {'OK' if got == want else 'MISMATCH'} ({got})")
        print(f"params: {'OK' if pc == claimed else 'MISMATCH'} (counted {pc}, claimed {claimed})")
        print(f"signed: {'yes' if doc['integrity'].get('signature') else 'NO (unsigned)'}")
        sys.exit(0 if got == want and pc == claimed else 1)
    doc["integrity"]["content_hash"] = compute_hash(doc)
    json.dump(doc, open(a.out or a.file, "w"), indent=2)
    print("rehashed", a.out or a.file, doc["integrity"]["content_hash"])

if __name__ == "__main__":
    main()
