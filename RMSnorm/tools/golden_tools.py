#!/usr/bin/env python3
"""Cong cu xem file golden .txt va trich tensor tu safetensors (khong can cai them thu vien).

  py tools/golden_tools.py inspect data/attn.hc_pre.y.txt
  py tools/golden_tools.py weights <file .safetensors | thu muc checkpoint>
  py tools/golden_tools.py weights <...> --key <ten tensor> --out data/w_norm.txt
  py tools/golden_tools.py extract-layers <thu muc checkpoint> --out-dir golden_RMSnorm
"""
import argparse
import glob
import json
import os
import struct
import sys


def inspect_txt(path, n_show=8):
    count, first, kinds, comments = 0, [], set(), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip().startswith(("//", "#")):          # dong chu thich
                comments.append(line.strip())
                continue
            for tok in line.replace(",", " ").split():
                count += 1
                if len(first) < n_show:
                    first.append(tok)
                if tok.lower().startswith("0x"):
                    kinds.add("hex co 0x")
                elif len(tok) in (4, 8) and all(c in "0123456789abcdefABCDEF" for c in tok):
                    kinds.add(f"hex {len(tok)} chu so (khong co 0x)")
                else:
                    kinds.add("thap phan")
    print(f"file        : {path}")
    if comments:
        print(f"dong chu thich ({len(comments)} dong), 3 dong dau:")
        for c in comments[:3]:
            print(f"    {c[:120]}")
    print(f"so gia tri  : {count}")
    print(f"dinh dang   : {', '.join(sorted(kinds)) or '(rong)'}")
    print(f"{n_show} so dau   : {first}")
    for d in (4096, 16384):
        if count % d == 0:
            print(f"chia het cho {d}: {count // d} hang x {d} cot")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def read_tensor(path, name):
    """Tra ve (danh sach float, shape). Chi doc dung phan byte cua tensor nay."""
    header, base = read_header(path)
    info = header[name]
    begin, end = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + begin)
        raw = f.read(end - begin)
    dt = info["dtype"]
    if dt == "BF16":                                  # bf16 = 16 bit cao cua fp32
        u16 = struct.unpack("<%dH" % (len(raw) // 2), raw)
        vals = [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in u16]
    elif dt == "F32":
        vals = list(struct.unpack("<%df" % (len(raw) // 4), raw))
    elif dt == "F16":
        vals = list(struct.unpack("<%de" % (len(raw) // 2), raw))
    else:
        sys.exit(f"dtype {dt} chua ho tro")
    return vals, info["shape"]


def shards_of(path):
    if os.path.isfile(path):
        return [path]
    return sorted(glob.glob(os.path.join(path, "**", "*.safetensors"), recursive=True))


def weights(path, key, out, grep):
    shards = shards_of(path)
    if not shards:
        sys.exit(f"khong tim thay file .safetensors o {path}")
    found = {}
    for s in shards:
        header, _ = read_header(s)                    # chi doc phan dau file, rat nhanh
        for k, v in header.items():
            if k != "__metadata__" and grep.lower() in k.lower():
                found[k] = (s, v["dtype"], v["shape"])
    if key is None:
        print(f"{len(found)} tensor co '{grep}' trong ten:")
        for k, (s, dt, sh) in sorted(found.items()):
            print(f"  {k}   {dt} {sh}   [{os.path.basename(s)}]")
        print("\nChon 1 ten roi chay lai voi --key <ten> --out <file.txt>")
        return
    if key in found:
        shard = found[key][0]
    else:
        hit = [s for s in shards if key in read_header(s)[0]]
        if not hit:
            sys.exit(f"khong co tensor '{key}'")
        shard = hit[0]
    vals, shape = read_tensor(shard, key)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join("%.9g" % v for v in vals) + "\n")
    print(f"da ghi {len(vals)} gia tri (shape {shape}) tu '{key}' -> {out}")
    print(f"8 so dau: {vals[:8]}")


def extract_layers(path, out_dir, suffix=None, layers=None):
    shards = shards_of(path)
    if not shards:
        sys.exit(f"khong tim thay file .safetensors o {path}")
    index = {}
    for s in shards:
        header, _ = read_header(s)
        for k in header:
            if k != "__metadata__":
                index[k] = s

    if layers is not None:
        targets = [(lid, os.path.join(out_dir, f"layer_{lid:02d}")) for lid in layers]
    else:
        layer_dirs = sorted(glob.glob(os.path.join(out_dir, "layer_*")))
        if not layer_dirs:
            sys.exit(f"khong tim thay thu muc layer_XX trong {out_dir}")
        targets = []
        for ld in layer_dirs:
            base = os.path.basename(ld)
            try:
                lid = int(base.split("_")[1])
            except (IndexError, ValueError):
                continue
            targets.append((lid, ld))

    suffixes = (
        [suffix]
        if suffix
        else [
            "input_layernorm.weight",
            "attn.norm.weight",
            "attn_norm.weight",
            "attention_norm.weight",
        ]
    )

    for lid, ld in targets:
        base = os.path.basename(ld)
        key = None
        for suf in suffixes:
            candidates = [
                f"model.layers.{lid}.{suf}",
                f"layers.{lid}.{suf}",
            ]
            key = next((c for c in candidates if c in index), None)
            if key is None:
                matches = [k for k in index if f"layers.{lid}." in k and k.endswith(suf)]
                if len(matches) == 1:
                    key = matches[0]
            if key is not None:
                break

        if key is None:
            print(f"[WARN] Khong tim thay tensor cho {base} (da thu: {', '.join(suffixes)})")
            if lid == targets[0][0]:
                sample = sorted(k for k in index if f".{lid}." in k and "norm" in k.lower())
                if sample:
                    print("       Cac tensor 'norm' cua layer nay trong safetensors:")
                    for s_key in sample:
                        print(f"         - {s_key}")
            continue

        os.makedirs(ld, exist_ok=True)
        vals, shape = read_tensor(index[key], key)
        out_path = os.path.join(ld, "w_norm.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join("%.9g" % v for v in vals) + "\n")
        print(f"da ghi {len(vals)} gia tri (shape {shape}) tu '{key}' -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("txt")
    b = sub.add_parser("weights")
    b.add_argument("path")
    b.add_argument("--key")
    b.add_argument("--out", default="w_norm.txt")
    b.add_argument("--grep", default="norm")
    c = sub.add_parser("extract-layers")
    c.add_argument("path")
    c.add_argument("--out-dir", default="golden_RMSnorm")
    c.add_argument("--suffix", default=None)
    c.add_argument("--layers", type=int, nargs="+", default=None)
    args = ap.parse_args()
    if args.cmd == "inspect":
        inspect_txt(args.txt)
    elif args.cmd == "weights":
        weights(args.path, args.key, args.out, args.grep)
    else:
        extract_layers(args.path, args.out_dir, args.suffix, args.layers)


if __name__ == "__main__":
    main()