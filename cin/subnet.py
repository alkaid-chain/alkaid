"""Alkaid subnet registry: verified, mathematically auto-split integer blocks.

Core formulation (HEXUXIU, 2027-01-01): the chain trades in integer matrix
blocks that are split by deterministic mathematics and carry their own
verification. A *subnet* registers a template (paid, staked); a buyer then
instantiates it with their own data (weights / scene / data seed). Miners
only ever see one uniform thing — an integer Block from a fixed kernel set.
The buyer supplies data, never code, so a malicious program is structurally
inexpressible in this tier. (A sandbox-module tier with higher stake and
miner opt-in is reserved in the design, not implemented here.)

Template = four parts, hash-committed at registration:
  1. graph shape      — how blocks depend on each other (pipeline / tiles /
                        rounds / segments)
  2. splitter         — deterministic algorithm: buyer data + params ->
                        block manifest. Anyone splitting the same instance
                        gets a bit-identical manifest (tested).
  3. verifier params  — audit rate, slash multiple
  4. metering         — unit + price per unit (micro-ACU, local bookkeeping)

Block = kernel_id (from FIXED_KERNELS, buyers cannot add kernels),
integer tensor I/O spec, input_hash (hash chain over deps + instance data),
fuel cap, price. Audit = spot-recompute a block from its committed inputs
and compare output bytes/hash; 1 bit off = slash. Settlement = escrow ->
per-block payout (85% miner / 15% fee pool, existing gateway semantics).

This module is local bookkeeping only: no chain transactions, no gateway
dispatch, no real money. Wiring points are documented in
underlayer/SUBNET.md.
"""
import hashlib
import json
from dataclasses import dataclass, field

# Fixed kernel set. This is the whole miner-side instruction set in the
# matrix-block tier: a buyer can choose kernels and supply integer data,
# but cannot express arbitrary code (no fs, no network, no syscalls —
# there is simply no kernel for them).
FIXED_KERNELS = frozenset({
    "matmul_i16",    # int16 weights x fixed-point activations (inference)
    "matmul_i8",     # int8 spec variant
    "elementwise",   # fixed-point elementwise / norm / residual
    "reduce",        # integer reduction (associative, order-free)
    "lut",           # lookup-table nonlinearity
    "train_inner",   # DiLoCo inner steps + deterministic compressor
    "ray_tile",      # fixed-point ray tile (rendering)
    "stencil",       # fixed-point stencil segment (scientific PDE)
    "mc_chunk",      # seeded Monte Carlo chunk (scientific)
})

FEE_BPS = 1500  # 15% fee pool, 85% to miner (existing gateway semantics)


class SubnetError(Exception):
    pass


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------- Block
@dataclass(frozen=True)
class Block:
    index: int
    kernel_id: str
    input_spec: str          # e.g. "i32[1536]" — integer tensor spec
    output_spec: str
    input_hash: str          # commits instance data + params + dep outputs
    fuel: int                # hard cap, buyer pre-pays
    price_micro: int
    params: tuple = ()       # canonical (key, value) pairs, JSON scalars
    deps: tuple = ()         # block indices this block depends on

    def params_dict(self):
        return dict(self.params)

    def manifest_entry(self):
        return {
            "index": self.index, "kernel": self.kernel_id,
            "in": self.input_spec, "out": self.output_spec,
            "input_hash": self.input_hash, "fuel": self.fuel,
            "price_micro": self.price_micro,
            "params": dict(self.params), "deps": list(self.deps),
        }


def make_block(index, kernel_id, input_spec, output_spec, instance_hash,
               fuel, price_micro, params=None, deps=()):
    if kernel_id not in FIXED_KERNELS:
        raise SubnetError(f"kernel {kernel_id!r} not in fixed kernel set")
    params = tuple(sorted((params or {}).items()))
    input_hash = _sha(_canon({
        "instance": instance_hash, "index": index, "kernel": kernel_id,
        "params": dict(params), "deps": list(deps)}))
    return Block(index, kernel_id, input_spec, output_spec, input_hash,
                 int(fuel), int(price_micro), params, tuple(deps))


# ------------------------------------------------------------------ Template
@dataclass(frozen=True)
class Template:
    template_id: str
    name: str
    graph_shape: str         # "layer-pipeline" | "tiles" | "rounds" | "segments"
    splitter_id: str         # key into SPLITTERS
    kernels: tuple           # subset of FIXED_KERNELS
    audit_rate_ppm: int      # audit probability per block, parts per million
    slash_multiple: int      # slash = multiple x block price (capped by bond)
    metering_unit: str       # "token" | "tile" | "inner-step" | "segment"
    price_per_unit_micro: int
    min_stake_micro: int     # registration stake (template bond)
    version: int = 1
    tier: str = "matrix"     # "matrix" now; "sandbox" reserved, not accepted

    def commitment(self):
        return {
            "template_id": self.template_id, "name": self.name,
            "graph_shape": self.graph_shape, "splitter_id": self.splitter_id,
            "kernels": list(self.kernels),
            "audit_rate_ppm": self.audit_rate_ppm,
            "slash_multiple": self.slash_multiple,
            "metering_unit": self.metering_unit,
            "price_per_unit_micro": self.price_per_unit_micro,
            "min_stake_micro": self.min_stake_micro,
            "version": self.version, "tier": self.tier,
        }

    def template_hash(self):
        return _sha(_canon(self.commitment()))


# -------------------------------------------------------------------- Ledger
class Ledger:
    """Local bookkeeping: balances, locked template stakes, miner bonds,
    job escrows, fee pool. Conservation: sum of everything is invariant
    except explicit mint() in tests/demo (faucet analogue)."""

    def __init__(self):
        self.balance = {}
        self.template_stake = {}   # (owner, template_id, version) -> micro
        self.miner_bond = {}       # miner -> micro
        self.escrow = {}           # job_id -> micro remaining
        self.fee_pool = 0
        self.slashed_total = 0

    def mint(self, who, micro):
        self.balance[who] = self.balance.get(who, 0) + micro

    def _debit(self, who, micro, what):
        if self.balance.get(who, 0) < micro:
            raise SubnetError(f"{who}: insufficient balance for {what}")
        self.balance[who] -= micro

    def total(self):
        return (sum(self.balance.values()) + sum(self.template_stake.values())
                + sum(self.miner_bond.values()) + sum(self.escrow.values())
                + self.fee_pool)


# ------------------------------------------------------------------ Registry
@dataclass
class Job:
    job_id: str
    template: Template
    buyer: str
    data: bytes
    data_hash: str
    params: dict
    blocks: list
    manifest_hash: str
    assignment: dict = field(default_factory=dict)   # block index -> miner
    outputs: dict = field(default_factory=dict)      # block index -> bytes
    output_hashes: dict = field(default_factory=dict)
    audited: dict = field(default_factory=dict)      # block index -> bool ok
    settled: bool = False

    @property
    def total_price(self):
        return sum(b.price_micro for b in self.blocks)


class Registry:
    def __init__(self, ledger=None):
        self.ledger = ledger or Ledger()
        self.templates = {}        # (template_id, version) -> Template
        self.template_owner = {}
        self.jobs = {}
        self._job_seq = 0

    # -- registration: template + stake, hash-committed -------------------
    def register_template(self, owner, template: Template, stake_micro):
        if template.tier != "matrix":
            raise SubnetError("only matrix tier is accepted (sandbox reserved)")
        unknown = set(template.kernels) - FIXED_KERNELS
        if unknown:
            raise SubnetError(f"kernels not in fixed set: {sorted(unknown)}")
        if template.splitter_id not in SPLITTERS:
            raise SubnetError(f"unknown splitter {template.splitter_id!r}")
        key = (template.template_id, template.version)
        if key in self.templates:
            raise SubnetError(f"template {key} already registered")
        if stake_micro < template.min_stake_micro:
            raise SubnetError(
                f"stake {stake_micro} < required {template.min_stake_micro}")
        self.ledger._debit(owner, stake_micro, "template stake")
        self.ledger.template_stake[(owner,) + key] = stake_micro
        self.templates[key] = template
        self.template_owner[key] = owner
        return template.template_hash()

    def register_miner(self, miner, bond_micro):
        self.ledger._debit(miner, bond_micro, "miner bond")
        self.ledger.miner_bond[miner] = \
            self.ledger.miner_bond.get(miner, 0) + bond_micro

    # -- instantiation: buyer data + params -> block manifest -------------
    def instantiate(self, buyer, template_id, data: bytes, data_hash,
                    params=None, version=1, escrow_micro=None):
        key = (template_id, version)
        if key not in self.templates:
            raise SubnetError(f"template {key} not registered")
        if _sha(data) != data_hash:
            raise SubnetError("buyer data hash mismatch")
        template = self.templates[key]
        params = dict(params or {})
        instance_hash = _sha(_canon({
            "template_hash": template.template_hash(),
            "data_hash": data_hash, "params": params}))
        blocks = SPLITTERS[template.splitter_id](
            template, data, params, instance_hash)
        for b in blocks:
            if b.kernel_id not in template.kernels:
                raise SubnetError(
                    f"splitter emitted kernel {b.kernel_id} outside template")
        total = sum(b.price_micro for b in blocks)
        escrow = total if escrow_micro is None else escrow_micro
        if escrow < total:
            raise SubnetError(f"escrow {escrow} < job price {total}")
        self.ledger._debit(buyer, escrow, "job escrow")
        self._job_seq += 1
        job_id = f"job-{self._job_seq}"
        self.ledger.escrow[job_id] = escrow
        manifest_hash = _sha(_canon([b.manifest_entry() for b in blocks]))
        job = Job(job_id, template, buyer, data, data_hash, params,
                  blocks, manifest_hash)
        self.jobs[job_id] = job
        return job

    # -- execution: miners claim blocks, submit output bytes --------------
    def assign(self, job: Job, miners):
        """Round-robin deterministic assignment (scheduling policy is a
        gateway concern; the registry only records who owes which block)."""
        if not miners:
            raise SubnetError("no miners")
        for i, b in enumerate(job.blocks):
            job.assignment[b.index] = miners[i % len(miners)]
        return job.assignment

    def submit_output(self, job: Job, block_index, miner, output: bytes):
        if job.assignment.get(block_index) != miner:
            raise SubnetError(f"block {block_index} not assigned to {miner}")
        job.outputs[block_index] = output
        prev = job.output_hashes.get(block_index - 1, "0" * 64)
        job.output_hashes[block_index] = _sha(
            bytes.fromhex(prev) + bytes.fromhex(
                job.blocks[block_index].input_hash) + output)
        return job.output_hashes[block_index]

    # -- audit: spot-recompute, 1 bit off = slash --------------------------
    def audit_block(self, job: Job, block_index):
        """Recompute one block from committed inputs; compare bytes.
        On mismatch slash the miner's bond (slash_multiple x block price,
        capped by bond) to the buyer. Returns True iff honest."""
        if block_index not in job.outputs:
            raise SubnetError(f"block {block_index} has no output to audit")
        block = job.blocks[block_index]
        expected = EXECUTORS[job.template.splitter_id](job, block)
        ok = expected == job.outputs[block_index]
        job.audited[block_index] = ok
        if not ok:
            miner = job.assignment[block_index]
            want = block.price_micro * job.template.slash_multiple
            bond = self.ledger.miner_bond.get(miner, 0)
            slash = min(want, bond)
            self.ledger.miner_bond[miner] = bond - slash
            self.ledger.balance[job.buyer] = \
                self.ledger.balance.get(job.buyer, 0) + slash
            self.ledger.slashed_total += slash
        return ok

    def audit_sample(self, job: Job, seed: bytes):
        """Deterministic audit selection: block i is audited iff
        sha256(seed || job_id || i) mod 1e6 < audit_rate_ppm.
        Seed must be committed after outputs (or be a future block hash)
        so miners cannot predict which blocks get checked."""
        picked = []
        for b in job.blocks:
            h = int.from_bytes(hashlib.sha256(
                seed + job.job_id.encode() + b.index.to_bytes(4, "big")
            ).digest()[:8], "big")
            if h % 1_000_000 < job.template.audit_rate_ppm:
                picked.append(b.index)
        return picked

    # -- settlement: escrow -> miners per accepted block -------------------
    def settle(self, job: Job):
        """Pay each block's miner 85%, fee pool 15%. Blocks that failed
        audit are not paid; their price refunds to the buyer. Leftover
        escrow refunds. Returns payout dict. Conservation holds."""
        if job.settled:
            raise SubnetError("job already settled")
        missing = [b.index for b in job.blocks if b.index not in job.outputs]
        if missing:
            raise SubnetError(f"blocks without output: {missing}")
        payouts = {}
        spent = 0
        for b in job.blocks:
            if job.audited.get(b.index) is False:
                continue  # cheat: no pay, price stays for refund
            miner = job.assignment[b.index]
            pay = b.price_micro * (10000 - FEE_BPS) // 10000
            fee = b.price_micro - pay
            self.ledger.balance[miner] = \
                self.ledger.balance.get(miner, 0) + pay
            self.ledger.fee_pool += fee
            payouts[miner] = payouts.get(miner, 0) + pay
            spent += b.price_micro
        escrow = self.ledger.escrow.pop(job.job_id)
        refund = escrow - spent
        if refund:
            self.ledger.balance[job.buyer] = \
                self.ledger.balance.get(job.buyer, 0) + refund
        job.settled = True
        return {"payouts": payouts, "refund": refund,
                "fee_pool": self.ledger.fee_pool}


# ------------------------------------------------------------- four splitters
# Each splitter: (template, buyer_data, params, instance_hash) -> [Block].
# Deterministic: same inputs -> bit-identical manifest. Buyer data is data:
# weights hash / scene JSON / task seed / problem spec. No code anywhere.

def _split_inference(template, data, params, instance_hash):
    """Layer pipeline over the integer shard spec. Buyer data = weights
    commitment (spec_hash hex). Params: config (HF config.json dict or
    ModelConfig dict — any dense model), block_layers, tokens; legacy
    layers/hidden params still work (MiniCPM5-1B defaults). Execution
    stays in cin/shard*.py + gateway, not reimplemented here."""
    from cin.shard import ModelConfig
    cfg = None
    if params.get("config"):
        raw = params["config"]
        try:
            cfg = (ModelConfig.from_hf_config(raw, name=params.get("name"))
                   if "hidden_size" in raw else ModelConfig.from_dict(raw))
        except (ValueError, KeyError) as e:
            raise SubnetError(f"unsupported dense config: {e}")
    layers = cfg.layers if cfg else int(params.get("layers", 24))
    hidden = cfg.hidden if cfg else int(params.get("hidden", 1536))
    block_layers = int(params.get("block_layers", 8))
    tokens = int(params.get("tokens", 1))
    blocks, idx, start = [], 0, 0
    while start < layers:
        end = min(layers, start + block_layers)
        n = end - start
        blocks.append(make_block(
            idx, "matmul_i16", f"i32[{hidden}]", f"i32[{hidden}]",
            instance_hash,
            fuel=n * tokens * hidden * hidden,
            price_micro=n * tokens * template.price_per_unit_micro,
            params={"layer_start": start, "layer_end": end,
                    "tokens": tokens, "spec": data.decode()[:64],
                    **({"config": cfg.to_dict()} if cfg else {})},
            deps=(idx - 1,) if idx else ()))
        idx += 1
        start = end
    return blocks


def _split_training(template, data, params, instance_hash):
    """DiLoCo rounds: one block per (round, miner slot). Buyer data =
    task seed (data distribution commitment). Wraps cin/training.py."""
    miners = int(params.get("miners", 3))
    rounds = int(params.get("rounds", 1))
    steps = int(params.get("inner_steps", 50))
    dim = int(params.get("dim", 128))
    blocks, idx = [], 0
    for r in range(rounds):
        for m in range(miners):
            blocks.append(make_block(
                idx, "train_inner", f"i32[{dim}]", "blob",
                instance_hash, fuel=steps * dim,
                price_micro=steps * template.price_per_unit_micro,
                params={"round": r, "slot": m, "inner_steps": steps,
                        "dim": dim,
                        "density_ppm": int(params.get("density", 0.1) * 1e6),
                        "bits": int(params.get("bits", 8))},
                deps=tuple(range(idx - miners, idx)) if r else ()))
            idx += 1
    return blocks


def _split_rendering(template, data, params, instance_hash):
    """Row tiles. Buyer data = scene JSON (integer spheres); params w/h/tiles."""
    scene = json.loads(data.decode())
    w, h = int(params.get("w", 96)), int(params.get("h", 96))
    tiles = int(params.get("tiles", 3))
    from cin import render_tile as R
    blocks = []
    for i, (y0, y1) in enumerate(R.split_tiles(h, tiles)):
        blocks.append(make_block(
            i, "ray_tile", f"scene[{len(scene)}]", f"u8[{w * (y1 - y0) * 3}]",
            instance_hash, fuel=w * (y1 - y0) * max(1, len(scene)),
            price_micro=(y1 - y0) * template.price_per_unit_micro,
            params={"y0": y0, "y1": y1, "w": w, "h": h}))
    return blocks


def _split_scientific(template, data, params, instance_hash):
    """Heat segments or Monte Carlo chunks. Buyer data = problem JSON."""
    spec = json.loads(data.decode())
    blocks = []
    if spec.get("mode", "heat") == "heat":
        segments = int(params.get("segments", 4))
        steps = int(params.get("steps_per_segment", 250))
        n = int(params.get("n", 256))
        for i in range(segments):
            blocks.append(make_block(
                i, "stencil", f"i64[{n}]", f"i64[{n}]", instance_hash,
                fuel=steps * n,
                price_micro=steps * template.price_per_unit_micro,
                params={"segment": i, "steps": steps, "n": n},
                deps=(i - 1,) if i else ()))
    else:
        chunks = int(params.get("chunks", 3))
        samples = int(params.get("samples_per_chunk", 20000))
        for i in range(chunks):
            blocks.append(make_block(
                i, "mc_chunk", "seed", "i64", instance_hash,
                fuel=samples,
                price_micro=samples * template.price_per_unit_micro // 1000,
                params={"chunk": i, "samples": samples,
                        "seed": int(spec["seed"]) + i}))
    return blocks


SPLITTERS = {
    "inference-layers": _split_inference,
    "training-diloco": _split_training,
    "rendering-tiles": _split_rendering,
    "scientific-segments": _split_scientific,
}


# ------------------------------------------------------------- four executors
# Executor: (job, block) -> output bytes, recomputed from committed inputs.
# This is both the miner's compute path in the demo and the auditor's
# recompute path — same function, which is the point of bit-exactness.

def _exec_inference(job, block):
    raise SubnetError(
        "inference execution lives in cin/shard*.py + gateway "
        "(needs weight blocks); registry only splits/audits the manifest")


def _exec_training(job, block):
    """One DiLoCo miner round. State (w, ef) is derived deterministically
    by replaying prior rounds — audit recompute does exactly this."""
    import numpy as np
    from cin import training as T
    p = block.params_dict()
    task_seed = int(job.data.decode())
    w_true = T.true_weights(task_seed, dim=p["dim"])
    miners = int(job.params.get("miners", 3))
    w = np.zeros(p["dim"], dtype=np.int32)
    velocity = np.zeros(p["dim"], dtype=np.int64)
    ef = [np.zeros(p["dim"], dtype=np.int32) for _ in range(miners)]
    density, bits = p["density_ppm"] / 1e6, p["bits"]
    blob = None
    for r in range(p["round"] + 1):
        blobs = []
        for m in range(miners):
            commitment, b, ef[m] = T.miner_round(
                w, data_seed=1000 + m, steps=p["inner_steps"],
                ef_state=ef[m], w_true=w_true, density=density, bits=bits)
            blobs.append(b)
            if r == p["round"] and m == p["slot"]:
                blob = b
        if r < p["round"]:
            w, velocity = T.outer_step(
                w, velocity, blobs,
                use_momentum=(density >= 1.0 and bits == 8))
    return blob


def _exec_rendering(job, block):
    from cin import render_tile as R
    p = block.params_dict()
    scene = tuple((s[0], s[1], s[2], s[3], tuple(s[4]))
                  for s in json.loads(job.data.decode()))
    return R.render_rows(p["y0"], p["y1"], p["w"], p["h"], scene)


def _exec_scientific(job, block):
    import struct
    from cin import sci_compute as SC
    p = block.params_dict()
    if block.kernel_id == "mc_chunk":
        return struct.pack("<q", SC.mc_pi_chunk(p["seed"], p["samples"]))
    u = SC.initial_state(p["n"])
    for _ in range(p["segment"] + 1):
        u = SC.heat_steps(u, p["steps"])
    return u.astype("<i8").tobytes()


EXECUTORS = {
    "inference-layers": _exec_inference,
    "training-diloco": _exec_training,
    "rendering-tiles": _exec_rendering,
    "scientific-segments": _exec_scientific,
}


def compute_block(job, block):
    """Miner-side compute: same deterministic function the auditor runs."""
    return EXECUTORS[job.template.splitter_id](job, block)


# -------------------------------------------------------- first four templates
# Prices/stakes are placeholders for local bookkeeping — real parameters
# are HEXUXIU's call (see SUBNET.md). Audit/slash defaults follow the
# measured audit economics: p=0.5% sampling needs slash multiple ~500 for
# sub-1% audit cost; demo templates audit harder.
def default_templates():
    return [
        Template(
            "inference", "Integer shard inference", "layer-pipeline",
            "inference-layers", ("matmul_i16", "matmul_i8", "elementwise",
                                 "reduce", "lut"),
            audit_rate_ppm=5000, slash_multiple=500,
            metering_unit="layer-token", price_per_unit_micro=10,
            min_stake_micro=1_000_000),
        Template(
            "training", "DiLoCo integer training", "rounds",
            "training-diloco", ("train_inner", "reduce"),
            audit_rate_ppm=5000, slash_multiple=500,
            metering_unit="inner-step", price_per_unit_micro=2,
            min_stake_micro=1_000_000),
        Template(
            "rendering", "Integer tile rendering", "tiles",
            "rendering-tiles", ("ray_tile",),
            audit_rate_ppm=100_000, slash_multiple=100,
            metering_unit="row", price_per_unit_micro=50,
            min_stake_micro=100_000),
        Template(
            "scientific", "Fixed-point scientific compute", "segments",
            "scientific-segments", ("stencil", "mc_chunk", "reduce"),
            audit_rate_ppm=100_000, slash_multiple=100,
            metering_unit="step", price_per_unit_micro=1,
            min_stake_micro=100_000),
    ]


def demo():
    """End-to-end: register rendering template (staked) -> buyer supplies
    scene -> instantiate -> 3 miners claim tiles -> audit -> settle.
    Then a cheating miner flips 1 bit and gets slashed."""
    reg = Registry()
    led = reg.ledger
    for who in ("template-owner", "buyer", "miner-a", "miner-b", "miner-c"):
        led.mint(who, 10_000_000)
    total0 = led.total()
    for t in default_templates():
        reg.register_template("template-owner", t, t.min_stake_micro)
    for m in ("miner-a", "miner-b", "miner-c"):
        reg.register_miner(m, 1_000_000)

    from cin import render_tile as R
    scene = [list(s[:4]) + [list(s[4])] for s in R.DEFAULT_SCENE]
    data = json.dumps(scene).encode()
    job = reg.instantiate("buyer", "rendering", data, _sha(data),
                          params={"w": 96, "h": 96, "tiles": 3})
    reg.assign(job, ["miner-a", "miner-b", "miner-c"])
    for b in job.blocks:
        reg.submit_output(job, b.index, job.assignment[b.index],
                          compute_block(job, b))
    audits = [reg.audit_block(job, b.index) for b in job.blocks]
    result = reg.settle(job)
    frame = b"".join(job.outputs[i] for i in sorted(job.outputs))
    print(f"render job {job.job_id}: {len(job.blocks)} blocks, "
          f"price {job.total_price} micro, manifest {job.manifest_hash[:16]}…")
    print(f"audits honest: {audits}; payouts {result['payouts']}; "
          f"fee_pool {result['fee_pool']}; frame {len(frame)} bytes "
          f"sha {hashlib.sha256(frame).hexdigest()[:16]}…")

    # cheat: flip 1 bit in tile 1
    job2 = reg.instantiate("buyer", "rendering", data, _sha(data),
                           params={"w": 96, "h": 96, "tiles": 3})
    reg.assign(job2, ["miner-a", "miner-b", "miner-c"])
    for b in job2.blocks:
        out = bytearray(compute_block(job2, b))
        if b.index == 1:
            out[0] ^= 1
        reg.submit_output(job2, b.index, job2.assignment[b.index], bytes(out))
    ok = reg.audit_block(job2, 1)
    bond_before = 1_000_000
    result2 = reg.settle(job2)
    print(f"cheat audit ok={ok} (want False); slashed {led.slashed_total} "
          f"micro; miner-b bond {bond_before} -> {led.miner_bond['miner-b']}; "
          f"payouts {result2['payouts']}; refund {result2['refund']}")
    print(f"conservation: total {total0} -> {led.total()} "
          f"({'OK' if total0 == led.total() else 'BROKEN'})")
    return reg


if __name__ == "__main__":
    demo()
