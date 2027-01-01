#!/usr/bin/env python3
"""Shard weight-cache distribution: per-layer bundles + verified fetch.

The integer cache is deterministic (spec_hash on chain), so bundles
can be served by any untrusted mirror: the miner verifies SHA256 of
every bundle and every file inside against index.json before use,
and refuses on mismatch. A miner only downloads the layers it
claims (+ embed/head when its range touches them) instead of the
full HF weights + local cache build.

Pack (operator side, once per spec version):
  python3 -m cin.shard_cache_dl pack --cache shard-cache \
      --out downloads-staging/shard-cache
  -> index.json, manifest.json, L0.tar.gz .. L23.tar.gz,
     embed.tar.gz, head.tar.gz   (upload the dir as-is)

Fetch (miner side; install.sh --shard calls this):
  python3 -m cin.shard_cache_dl fetch --layers 0:8 --dest shard-cache
  base URL from --base or $ALKAID_SHARD_CACHE_URL, default
  https://github.com/alkaid-chain/alkaid/releases/download/shard-cache-v3/
  A local directory path or file:// URL also works (tests/mirrors).
"""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import urllib.request

DEFAULT_BASE = "https://github.com/alkaid-chain/alkaid/releases/download/shard-cache-v3/"
LAYERS = 24
LAYER_KEYS = ("q", "k", "v", "o", "gate", "up", "down", "ln1", "ln2")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def bundle_members(cache_dir, name):
    """Files (relative names) that go into bundle `name`."""
    if name == "embed":
        for cand in ("embed_bf16.npy", "embed_i8.npy"):
            if os.path.exists(os.path.join(cache_dir, cand)):
                return [cand]
        raise FileNotFoundError("no embed file in cache")
    if name == "head":
        return ["lm.npy", "fn.npy"]
    li = int(name[1:])
    return [f"L{li}.{k}.npy" for k in LAYER_KEYS]


def pack(cache_dir, out_dir, layers=range(LAYERS), log=print):
    os.makedirs(out_dir, exist_ok=True)
    man = json.load(open(os.path.join(cache_dir, "manifest.json")))
    index = {"model": man.get("model"), "spec_hash": man.get("spec_hash"),
             "weight_bits": man.get("weight_bits", 16), "bundles": {},
             "files": {}}
    # cache manifest itself, served plain; miner verifies its hash
    man_src = os.path.join(cache_dir, "manifest.json")
    man_dst = os.path.join(out_dir, "manifest.json")
    with open(man_src, "rb") as fsrc, open(man_dst, "wb") as fdst:
        fdst.write(fsrc.read())
    index["files"]["manifest.json"] = {
        "sha256": sha256_file(man_dst), "size": os.path.getsize(man_dst)}
    names = [f"L{li}" for li in layers] + ["embed", "head"]
    for name in names:
        members = bundle_members(cache_dir, name)
        out_path = os.path.join(out_dir, name + ".tar.gz")
        member_hashes = {}
        with tarfile.open(out_path, "w:gz", compresslevel=1) as tf:
            for m in members:
                src = os.path.join(cache_dir, m)
                member_hashes[m] = sha256_file(src)
                tf.add(src, arcname=m)
        index["bundles"][name] = {
            "file": name + ".tar.gz",
            "sha256": sha256_file(out_path),
            "size": os.path.getsize(out_path),
            "members": member_hashes}
        log(f"packed {name}.tar.gz "
            f"{index['bundles'][name]['size'] / 1e6:.1f}MB")
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    total = sum(b["size"] for b in index["bundles"].values())
    log(f"index.json spec_hash={index['spec_hash']} "
        f"bundles={len(names)} total={total / 1e6:.0f}MB")
    return index


def _read(base, name):
    """Read `name` from base (http(s) URL, file:// URL, or local dir)."""
    if base.startswith(("http://", "https://")):
        url = base.rstrip("/") + "/" + name
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()
    path = base[7:] if base.startswith("file://") else base
    with open(os.path.join(path, name), "rb") as f:
        return f.read()


def parse_layers(spec):
    ranges = []
    for part in str(spec).split(","):
        a, b = part.split(":")
        a, b = int(a), int(b)
        if not (0 <= a < b <= LAYERS):
            raise ValueError(f"bad layer range {part!r} (0..{LAYERS})")
        ranges.append((a, b))
    return ranges


def needed_bundles(ranges):
    names = []
    for a, b in ranges:
        names += [f"L{li}" for li in range(a, b)]
    if any(a == 0 for a, _ in ranges):
        names.append("embed")
    if any(b == LAYERS for _, b in ranges):
        names.append("head")
    return sorted(set(names), key=lambda n: (n in ("embed", "head"), n))


def fetch(base, dest, ranges, log=print, expected_spec_hash=None):
    """Download+verify the bundles for `ranges` into cache dir `dest`.
    Raises SystemExit on any hash mismatch (nothing half-installed:
    files land via temp + rename after verification)."""
    os.makedirs(dest, exist_ok=True)
    index = json.loads(_read(base, "index.json"))
    spec_hash = index.get("spec_hash")
    if expected_spec_hash and spec_hash != expected_spec_hash:
        raise SystemExit(
            f"shard cache spec_hash {spec_hash} != expected "
            f"{expected_spec_hash}; refusing download")
    log(f"shard cache index: model={index.get('model')} "
        f"spec_hash={str(spec_hash)[:16]}...")
    # manifest.json (plain file, hash-checked)
    man_info = index["files"]["manifest.json"]
    man_path = os.path.join(dest, "manifest.json")
    if not (os.path.exists(man_path)
            and sha256_file(man_path) == man_info["sha256"]):
        data = _read(base, "manifest.json")
        if sha256_bytes(data) != man_info["sha256"]:
            raise SystemExit("manifest.json hash mismatch; refusing")
        _atomic_write(man_path, data)
        log("manifest.json ok")
    for name in needed_bundles(ranges):
        info = index["bundles"].get(name)
        if info is None:
            raise SystemExit(f"index has no bundle {name}")
        members = info["members"]
        if all(os.path.exists(os.path.join(dest, m))
               and sha256_file(os.path.join(dest, m)) == h
               for m, h in members.items()):
            log(f"{name}: already present, hashes ok, skip download")
            continue
        log(f"{name}: downloading {info['file']} "
            f"({info['size'] / 1e6:.1f}MB) ...")
        data = _read(base, info["file"])
        if sha256_bytes(data) != info["sha256"]:
            raise SystemExit(
                f"{info['file']} bundle hash mismatch; refusing "
                "(mirror corrupt or wrong spec version)")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            seen = set()
            for member in tf.getmembers():
                m = os.path.basename(member.name)
                if m not in members or not member.isfile():
                    raise SystemExit(
                        f"{info['file']}: unexpected member "
                        f"{member.name!r}; refusing")
                content = tf.extractfile(member).read()
                if sha256_bytes(content) != members[m]:
                    raise SystemExit(
                        f"{m} hash mismatch inside {info['file']}; "
                        "refusing")
                _atomic_write(os.path.join(dest, m), content)
                seen.add(m)
            if seen != set(members):
                raise SystemExit(
                    f"{info['file']}: missing members "
                    f"{sorted(set(members) - seen)}; refusing")
        log(f"{name}: verified + installed")
    return index


def _atomic_write(path, data):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                               prefix=".dl-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cin.shard_cache_dl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--cache", default="shard-cache")
    p.add_argument("--out", required=True)
    p.add_argument("--layers", default=None,
                   help="e.g. 0:8 (default all 24; embed/head always)")
    f = sub.add_parser("fetch")
    f.add_argument("--layers", default="0:8")
    f.add_argument("--dest", default="shard-cache")
    f.add_argument("--base", default=None)
    f.add_argument("--expect-spec-hash", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        layers = range(LAYERS)
        if args.layers:
            layers = [li for a, b in parse_layers(args.layers)
                      for li in range(a, b)]
        pack(args.cache, args.out, layers=layers)
    else:
        base = (args.base or os.environ.get("ALKAID_SHARD_CACHE_URL")
                or DEFAULT_BASE)
        fetch(base, args.dest, parse_layers(args.layers),
              expected_spec_hash=args.expect_spec_hash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
