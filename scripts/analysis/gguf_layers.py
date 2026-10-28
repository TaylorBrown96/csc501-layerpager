#!/usr/bin/env python3
"""
gguf_layers.py - Map each transformer layer in a GGUF file to its byte range.

Reads the GGUF header and tensor table (no external packages needed), groups
tensors by layer using their names (blk.N.*), and prints the absolute file
offset and size of each layer. LayerPager uses this to know which pages
belong to which layer.

Usage:
  python3 scripts/analysis/gguf_layers.py model.gguf            # table
  python3 scripts/analysis/gguf_layers.py model.gguf --csv out.csv
  python3 scripts/analysis/gguf_layers.py model.gguf --tensors  # every tensor
"""
import argparse
import csv
import os
import re
import struct
import sys

# GGUF metadata value types
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
           6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
T_STRING, T_ARRAY = 8, 9


class Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt):
        size = struct.calcsize(fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise EOFError("unexpected end of file")
        return struct.unpack(fmt, data)[0]

    def string(self):
        n = self.unpack("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        if vtype in SCALARS:
            return self.unpack(SCALARS[vtype])
        if vtype == T_STRING:
            return self.string()
        if vtype == T_ARRAY:
            etype = self.unpack("<I")
            n = self.unpack("<Q")
            return [self.value(etype) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vtype}")


def parse(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        version = r.unpack("<I")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")

        meta = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.unpack("<I")
            val = r.value(vtype)
            # keep metadata small: skip huge arrays like the tokenizer vocab
            meta[key] = val if not isinstance(val, list) or len(val) < 64 else f"<array len={len(val)}>"

        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            ttype = r.unpack("<I")
            offset = r.unpack("<Q")
            tensors.append({"name": name, "dims": dims, "type": ttype, "rel_off": offset})

        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align

    file_size = os.path.getsize(path)
    # Size of each tensor = distance to the next one (handles every quant type
    # without needing block-size tables). Last tensor runs to end of file.
    tensors.sort(key=lambda t: t["rel_off"])
    for i, t in enumerate(tensors):
        t["abs_off"] = data_start + t["rel_off"]
        end = data_start + tensors[i + 1]["rel_off"] if i + 1 < len(tensors) else file_size
        t["size"] = end - t["abs_off"]
        m = re.match(r"blk\.(\d+)\.", t["name"])
        t["layer"] = int(m.group(1)) if m else -1
    return version, meta, data_start, file_size, tensors


def group_layers(tensors):
    layers = {}
    for t in tensors:
        g = layers.setdefault(t["layer"], {"layer": t["layer"], "start": t["abs_off"],
                                           "end": t["abs_off"] + t["size"], "bytes": 0, "n": 0})
        g["start"] = min(g["start"], t["abs_off"])
        g["end"] = max(g["end"], t["abs_off"] + t["size"])
        g["bytes"] += t["size"]
        g["n"] += 1
    return [layers[k] for k in sorted(layers)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--csv", help="write per-layer ranges to this CSV")
    ap.add_argument("--tensors", action="store_true", help="print every tensor too")
    a = ap.parse_args()

    version, meta, data_start, file_size, tensors = parse(a.gguf)
    layers = group_layers(tensors)
    mib = 1024 * 1024

    print(f"file:        {a.gguf}")
    print(f"gguf ver:    {version}")
    print(f"arch:        {meta.get('general.architecture', '?')}")
    print(f"name:        {meta.get('general.name', '?')}")
    print(f"file size:   {file_size / mib:.1f} MiB")
    print(f"data start:  {data_start} (alignment {meta.get('general.alignment', 32)})")
    print(f"tensors:     {len(tensors)}   layers: {sum(1 for l in layers if l['layer'] >= 0)}")
    print()
    print(f"{'layer':>6} {'tensors':>7} {'start':>14} {'end':>14} {'MiB':>9} {'contig':>7}")
    for l in layers:
        contig = "yes" if l["end"] - l["start"] == l["bytes"] else "NO"
        label = "other" if l["layer"] < 0 else str(l["layer"])
        print(f"{label:>6} {l['n']:>7} {l['start']:>14} {l['end']:>14} {l['bytes'] / mib:>9.2f} {contig:>7}")

    if a.tensors:
        print()
        for t in tensors:
            print(f"{t['layer']:>4} {t['abs_off']:>14} {t['size']:>12} type={t['type']:<3} {t['name']} {t['dims']}")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "start", "end", "bytes", "n_tensors"])
            for l in layers:
                w.writerow([l["layer"], l["start"], l["end"], l["bytes"], l["n"]])
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
