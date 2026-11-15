#!/usr/bin/env python3
"""
gguf_layers.py - Map each transformer layer in a GGUF file to its byte ranges.

Reads the GGUF header and tensor table (no external packages needed) and
groups tensors into units: one per transformer layer (blk.N.*) and one per
non-layer tensor (output, token_embd, output_norm, ...). LayerPager loads
this map to know which file pages belong to which layer.

A unit is not always one contiguous range. Tensors are stored in name order,
not layer order, and a layer can be split across the file (layer 21 of
qwen2.5-3b is in two pieces, with layers 3-9 in between). So the CSV has one
row per extent: a maximal run of file-adjacent tensors from the same unit.
Never treat [min start, max end) of a unit as its range.

Usage:
  python3 scripts/analysis/gguf_layers.py model.gguf                     # summary table
  python3 scripts/analysis/gguf_layers.py model.gguf --csv map.csv       # one row per extent
  python3 scripts/analysis/gguf_layers.py model.gguf --tensor-csv t.csv  # one row per tensor
  python3 scripts/analysis/gguf_layers.py model.gguf --tensors           # print every tensor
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

# ggml_type ids (third_party/llama.cpp/ggml/include/ggml.h), for readable output
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
              26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
              35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0"}

MIB = 1024 * 1024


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
    # without needing block-size tables; includes any alignment padding, which
    # is harmless for paging). The last tensor runs to the end of the file.
    tensors.sort(key=lambda t: t["rel_off"])
    for i, t in enumerate(tensors):
        t["abs_off"] = data_start + t["rel_off"]
        end = data_start + tensors[i + 1]["rel_off"] if i + 1 < len(tensors) else file_size
        t["size"] = end - t["abs_off"]
        m = re.match(r"blk\.(\d+)\.", t["name"])
        if m:
            t["layer"], t["unit"] = int(m.group(1)), "blk"
        else:
            # non-layer tensors: one unit each, named by the tensor's base name
            # (output.weight -> output, token_embd.weight -> token_embd)
            t["layer"], t["unit"] = -1, t["name"].split(".")[0]
    return version, meta, data_start, file_size, tensors


def build_extents(tensors):
    """Split the tensors (already in file order) into maximal runs that belong
    to the same unit. Returns extents sorted by unit (non-layer units first,
    then layers 0..N-1), and by file offset within a unit."""
    extents = []
    for t in tensors:
        key = (t["layer"], t["unit"])
        if extents and extents[-1]["key"] == key:
            e = extents[-1]
            e["end"] = t["abs_off"] + t["size"]
            e["n"] += 1
        else:
            extents.append({"key": key, "layer": t["layer"], "unit": t["unit"],
                            "start": t["abs_off"], "end": t["abs_off"] + t["size"], "n": 1})
    extents.sort(key=lambda e: (e["layer"], e["unit"], e["start"]))
    part = {}
    for e in extents:
        e["bytes"] = e["end"] - e["start"]
        e["part"] = part.get(e["key"], 0)
        part[e["key"]] = e["part"] + 1
    for e in extents:
        e["n_parts"] = part[e["key"]]
    return extents


def unit_label(e):
    return e["unit"] if e["layer"] < 0 else str(e["layer"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--csv", help="write one row per extent to this CSV")
    ap.add_argument("--tensor-csv", help="write one row per tensor to this CSV")
    ap.add_argument("--tensors", action="store_true", help="print every tensor too")
    ap.add_argument("--page", type=int, default=4096, help="page size for the alignment check (default 4096)")
    a = ap.parse_args()

    version, meta, data_start, file_size, tensors = parse(a.gguf)
    extents = build_extents(tensors)
    layer_ext = [e for e in extents if e["layer"] >= 0]
    n_layers = len({e["layer"] for e in layer_ext})

    print(f"file:        {a.gguf}")
    print(f"gguf ver:    {version}")
    print(f"arch:        {meta.get('general.architecture', '?')}")
    print(f"name:        {meta.get('general.name', '?')}")
    print(f"file size:   {file_size} bytes ({file_size / MIB:.1f} MiB)")
    print(f"data start:  {data_start} (alignment {meta.get('general.alignment', 32)})")
    print(f"tensors:     {len(tensors)}   layers: {n_layers}   extents: {len(extents)}")
    print()

    # One row per unit; a split unit lists each extent on its own line below it.
    print(f"{'unit':>11} {'tensors':>7} {'MiB':>8} {'extents':>7}   {'start':>13} {'end':>13}")
    i = 0
    while i < len(extents):
        parts = extents[i:i + extents[i]["n_parts"]]
        n = sum(p["n"] for p in parts)
        mib = sum(p["bytes"] for p in parts) / MIB
        first = parts[0]
        print(f"{unit_label(first):>11} {n:>7} {mib:>8.2f} {len(parts):>7}   "
              f"{first['start']:>13} {first['end']:>13}")
        for p in parts[1:]:
            print(f"{'':>11} {'':>7} {'':>8} {'':>7}   {p['start']:>13} {p['end']:>13}")
        i += len(parts)

    split = sorted({unit_label(e) for e in extents if e["n_parts"] > 1}, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else s))
    starts_al = sum(e["start"] % a.page == 0 for e in layer_ext)
    ends_al = sum(e["end"] % a.page == 0 for e in layer_ext)
    layer_bytes = sum(e["bytes"] for e in layer_ext)
    other_bytes = sum(e["bytes"] for e in extents if e["layer"] < 0)
    print()
    print(f"split units (more than one extent): {', '.join(split) if split else 'none'}")
    print(f"layer extents on a {a.page}-byte boundary: starts {starts_al}/{len(layer_ext)}, "
          f"ends {ends_al}/{len(layer_ext)}")
    print(f"layers total:     {layer_bytes / MIB:.1f} MiB")
    print(f"non-layer total:  {other_bytes / MIB:.1f} MiB")

    if a.tensors:
        print()
        for t in tensors:
            print(f"{t['layer']:>4} {t['abs_off']:>14} {t['size']:>12} "
                  f"{GGML_TYPES.get(t['type'], t['type']):<6} {t['name']} {t['dims']}")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "unit", "part", "start", "end", "bytes", "n_tensors"])
            for e in extents:
                w.writerow([e["layer"], e["unit"], e["part"], e["start"], e["end"], e["bytes"], e["n"]])
        print(f"\nwrote {a.csv} ({len(extents)} extents)")

    if a.tensor_csv:
        with open(a.tensor_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "unit", "name", "type", "start", "end", "bytes", "dims"])
            for t in tensors:
                w.writerow([t["layer"], t["unit"], t["name"], GGML_TYPES.get(t["type"], t["type"]),
                            t["abs_off"], t["abs_off"] + t["size"], t["size"],
                            "x".join(str(d) for d in t["dims"])])
        print(f"wrote {a.tensor_csv} ({len(tensors)} tensors)")


if __name__ == "__main__":
    main()
