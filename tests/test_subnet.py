"""Subnet registry: template registration+stake, deterministic splitting,
buyer-data instantiation, uniform blocks, audit/slash, settlement.
Run: python3 -m pytest tests/test_subnet.py  (or plain python3)."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cin import subnet as SN
from cin import render_tile as R


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _registry():
    reg = SN.Registry()
    for who in ("owner", "buyer", "m1", "m2", "m3"):
        reg.ledger.mint(who, 10_000_000)
    for t in SN.default_templates():
        reg.register_template("owner", t, t.min_stake_micro)
    for m in ("m1", "m2", "m3"):
        reg.register_miner(m, 1_000_000)
    return reg


def _scene_data():
    return json.dumps(
        [list(s[:4]) + [list(s[4])] for s in R.DEFAULT_SCENE]).encode()


def test_four_templates_registered_with_stake_locked():
    reg = _registry()
    assert set(k[0] for k in reg.templates) == {
        "inference", "training", "rendering", "scientific"}
    locked = sum(reg.ledger.template_stake.values())
    assert locked == sum(t.min_stake_micro for t in SN.default_templates())
    for t in reg.templates.values():
        assert set(t.kernels) <= SN.FIXED_KERNELS
        assert t.template_hash() == SN.Template(
            **{**t.__dict__}).template_hash()


def test_registration_rejections():
    reg = SN.Registry()
    reg.ledger.mint("owner", 10_000_000)
    t = SN.default_templates()[2]  # rendering
    try:
        reg.register_template("owner", t, t.min_stake_micro - 1)
        assert False, "under-staked registration accepted"
    except SN.SubnetError:
        pass
    reg.register_template("owner", t, t.min_stake_micro)
    try:
        reg.register_template("owner", t, t.min_stake_micro)
        assert False, "duplicate registration accepted"
    except SN.SubnetError:
        pass
    bad = SN.Template("evil", "evil", "tiles", "rendering-tiles",
                      ("ray_tile", "exec_shell"), 1, 1, "row", 1, 1)
    try:
        reg.register_template("owner", bad, 1)
        assert False, "non-fixed kernel accepted"
    except SN.SubnetError:
        pass
    sandbox = SN.Template("sb", "sb", "tiles", "rendering-tiles",
                          ("ray_tile",), 1, 1, "row", 1, 1, tier="sandbox")
    try:
        reg.register_template("owner", sandbox, 1)
        assert False, "sandbox tier accepted before it exists"
    except SN.SubnetError:
        pass


def test_splitter_determinism_all_templates():
    """Same buyer data + params -> bit-identical manifest, every template."""
    cases = [
        ("inference", b"4bfccffacf7ad56fbc544742dba1e2d1bd3a5339eb19cfeb09"
                      b"af916b14f325db", {"layers": 24, "block_layers": 8,
                                          "tokens": 4}),
        ("training", b"7", {"miners": 3, "rounds": 2, "inner_steps": 50}),
        ("rendering", _scene_data(), {"w": 96, "h": 96, "tiles": 3}),
        ("scientific", json.dumps({"mode": "heat"}).encode(),
         {"segments": 4, "steps_per_segment": 250}),
        ("scientific", json.dumps({"mode": "mc", "seed": 12345}).encode(),
         {"chunks": 3, "samples_per_chunk": 20000}),
    ]
    for tid, data, params in cases:
        manifests = []
        for _ in range(2):
            reg = _registry()
            job = reg.instantiate("buyer", tid, data, _sha(data), params)
            manifests.append((job.manifest_hash,
                              [b.manifest_entry() for b in job.blocks]))
        assert manifests[0] == manifests[1], tid


def test_instantiation_rejections():
    reg = _registry()
    data = _scene_data()
    for tid, d, h, kw in [
        ("nope", data, _sha(data), {}),                    # unregistered
        ("rendering", data, "0" * 64, {}),                 # data hash mismatch
        ("rendering", data, _sha(data), {"escrow_micro": 1}),  # escrow short
    ]:
        try:
            reg.instantiate("buyer", tid, d, h, {"tiles": 3}, **kw)
            assert False, f"accepted bad instantiation {tid} {kw}"
        except SN.SubnetError:
            pass


def test_render_end_to_end_honest():
    reg = _registry()
    total0 = reg.ledger.total()
    data = _scene_data()
    job = reg.instantiate("buyer", "rendering", data, _sha(data),
                          {"w": 96, "h": 96, "tiles": 3})
    assert len(job.blocks) == 3
    assert all(b.kernel_id == "ray_tile" for b in job.blocks)
    reg.assign(job, ["m1", "m2", "m3"])
    for b in job.blocks:
        reg.submit_output(job, b.index, job.assignment[b.index],
                          SN.compute_block(job, b))
    assert all(reg.audit_block(job, b.index) for b in job.blocks)
    frame = b"".join(job.outputs[i] for i in sorted(job.outputs))
    assert frame == R.render_frame_tiled(n_miners=1)[0]
    res = reg.settle(job)
    assert sum(res["payouts"].values()) + res["fee_pool"] == job.total_price
    assert reg.ledger.total() == total0  # conservation


def test_cheat_one_bit_slashed_and_unpaid():
    reg = _registry()
    total0 = reg.ledger.total()
    data = _scene_data()
    job = reg.instantiate("buyer", "rendering", data, _sha(data),
                          {"w": 96, "h": 96, "tiles": 3})
    reg.assign(job, ["m1", "m2", "m3"])
    for b in job.blocks:
        out = bytearray(SN.compute_block(job, b))
        if b.index == 1:
            out[0] ^= 1
        reg.submit_output(job, b.index, job.assignment[b.index], bytes(out))
    assert reg.audit_block(job, 0) is True
    assert reg.audit_block(job, 1) is False
    block = job.blocks[1]
    want_slash = min(block.price_micro * job.template.slash_multiple,
                     1_000_000)
    assert reg.ledger.miner_bond["m2"] == 1_000_000 - want_slash
    assert reg.ledger.slashed_total == want_slash
    res = reg.settle(job)
    assert "m2" not in res["payouts"]          # cheat block unpaid
    assert res["refund"] == block.price_micro   # its price refunded
    assert reg.ledger.total() == total0


def test_scientific_and_training_blocks_execute_and_audit():
    reg = _registry()
    # scientific heat: 4 segments, audit last (replay from checkpoint 0)
    data = json.dumps({"mode": "heat"}).encode()
    job = reg.instantiate("buyer", "scientific", data, _sha(data),
                          {"segments": 4, "steps_per_segment": 50})
    reg.assign(job, ["m1", "m2", "m3"])
    for b in job.blocks:
        reg.submit_output(job, b.index, job.assignment[b.index],
                          SN.compute_block(job, b))
    assert all(reg.audit_block(job, b.index) for b in job.blocks)
    reg.settle(job)
    # training: 1 round x 3 slots, blob audit by replay
    job2 = reg.instantiate("buyer", "training", b"7", _sha(b"7"),
                           {"miners": 3, "rounds": 1, "inner_steps": 20})
    reg.assign(job2, ["m1", "m2", "m3"])
    for b in job2.blocks:
        reg.submit_output(job2, b.index, job2.assignment[b.index],
                          SN.compute_block(job2, b))
    assert all(reg.audit_block(job2, b.index) for b in job2.blocks)
    reg.settle(job2)


def test_audit_sample_deterministic_and_rate_bounded():
    reg = _registry()
    data = _scene_data()
    job = reg.instantiate("buyer", "rendering", data, _sha(data),
                          {"tiles": 3})
    a = reg.audit_sample(job, b"future-block-hash")
    b = reg.audit_sample(job, b"future-block-hash")
    assert a == b and all(0 <= i < 3 for i in a)


def test_inference_dense_multi_model_configs():
    """Inference template is config-driven: any dense model splits by
    its own layers/hidden; MoE config rejected loudly."""
    smollm = {"model_type": "llama", "hidden_size": 576,
              "intermediate_size": 1536, "num_hidden_layers": 30,
              "num_attention_heads": 9, "num_key_value_heads": 3,
              "vocab_size": 49152, "rope_theta": 100000,
              "rms_norm_eps": 1e-5, "hidden_act": "silu",
              "tie_word_embeddings": True}
    data = b"ab" * 32
    manifests = []
    for _ in range(2):
        reg = _registry()
        job = reg.instantiate("buyer", "inference", data, _sha(data),
                              {"config": smollm, "name": "smollm2-135m",
                               "block_layers": 10, "tokens": 4})
        manifests.append(job.manifest_hash)
        assert len(job.blocks) == 3
        assert [b.params_dict()["layer_end"] for b in job.blocks] == [10, 20, 30]
        assert job.blocks[0].input_spec == "i32[576]"
        assert job.blocks[0].params_dict()["config"]["name"] == "smollm2-135m"
    assert manifests[0] == manifests[1]  # deterministic split
    reg = _registry()
    moe = dict(smollm, num_local_experts=8)
    try:
        reg.instantiate("buyer", "inference", data, _sha(data),
                        {"config": moe})
        assert False, "MoE config accepted by dense template"
    except SN.SubnetError:
        pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
