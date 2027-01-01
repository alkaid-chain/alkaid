"""Impl 6+7: profile scheduling, dual-cache resume, EPLB, pricing.
No weights needed: fake block outputs (same pattern as
test_shard_gateway_fixes). Run: python3 tests/test_profile_sched.py
"""
import base64, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import profile_sched as PS
from cin import shard as S
from cin.shard_gateway import ShardBook

def prof(mid, lps, region="cn", bw=100, rtt=30, ranges=(), stab=0.99):
    p = PS.MinerProfile.from_declared(
        mid, ranges, True, True,
        {"region": region, "layers_per_sec": lps, "bw_mbps": bw,
         "rtt_ms": rtt})
    p.stability = stab
    return p

def test_declared_caps_and_measured_dominates():
    p = prof("liar", 10**9)
    assert p.decl_lps == PS.CAPS["layers_per_sec"]
    for _ in range(10):
        p.observe(0.8, 8, ok=True)          # really 10 layers/s
    assert p.lps < 100, p.lps               # measured dominates
    assert p.claim_deviation() > 10
    print("caps+measured ok, effective lps", round(p.lps, 1),
          "deviation", p.claim_deviation())

def test_plan_two_stage_picks_fast_near():
    pool = [prof("slow-far", 40, "us", ranges=[(0, 12), (12, 24)]),
            prof("fast-cn", 400, ranges=[(0, 12)]),
            prof("fast-cn2", 380, ranges=[(12, 24)]),
            prof("mid", 120, ranges=[(0, 8), (8, 16), (16, 24)])]
    plan = PS.plan_pipeline(pool, 24, act_bytes=16 * 6144)
    assert plan and plan["blocks"][0][0] == 0
    assert plan["blocks"][-1][1] == 24
    assert "slow-far" not in plan["miners"], plan
    assert len(set(plan["miners"])) == len(plan["miners"])
    print("plan ok", plan)

def test_recommend_ranges_asymmetric():
    pool = [prof("fast", 400), prof("mid", 150), prof("slow", 60),
            prof("weak", 20)]
    rec = PS.recommend_ranges(pool, 24, k=4)
    assert rec[0][1][0] == 0 and rec[-1][1][1] == 24
    sizes = [b - a for _, (a, b) in rec]
    # Bucket slow->fast (god batch 1): counts ascend with speed,
    # head lands on the fastest; not equal split
    assert sizes[0] < sizes[-1], rec
    assert sum(sizes) == 24
    print("recommend ok", rec)

def test_dual_cache_resume_unit():
    c = PS.PipelineCheckpoint(max_bytes=10**6)
    c.put("j", 0, 0, b"tok", "m0", 3)
    c.put("j", 0, 1, b"act-1", "m1", 3)
    assert c.resume("j", 0, 1) == b"act-1"
    assert c.resume_events[-1]["saved_blocks"] == 1
    assert c.kv_holder("j", 1)["miner"] == "m1"
    c._act[("j", 0, 1)] = (b"tampered", c._act[("j", 0, 1)][1])
    assert c.resume("j", 0, 1) is None      # corrupt never served
    print("dual cache unit ok")

def fake_complete(b, mid):
    t = b.poll(mid)
    assert t and t["kind"] == "shard", t
    job = b.jobs[t["job_id"]]
    if t["head"]:
        return b.complete(mid, t["job_id"], t["step"],
                          t["block_idx"], next_token=42,
                          logits_hash="ab" * 32)
    n = len(job.tokens) * S.iface_bytes_per_token(job.bits)
    return b.complete(mid, t["job_id"], t["step"], t["block_idx"],
                      output_b64=base64.b64encode(
                          b"\x02" * n).decode())

def test_gateway_auto_and_resume_after_miner_loss():
    b = ShardBook(reference_cache="/nonexistent",
                  task_timeout_s=0.05)
    decl = lambda lps, region="cn": {"region": region,
                                     "layers_per_sec": lps,
                                     "bw_mbps": 200, "rtt_ms": 30}
    b.register("fast0", "o0", [[0, 12]], True, False,
               declared=decl(400))
    b.register("dead1", "o1", [[12, 24]], False, True,
               declared=decl(390))
    b.register("backup1", "o2", [[12, 24]], False, True,
               declared=decl(200))
    b.register("slowfar", "o3", [[0, 24]], True, True,
               declared=decl(30, "us"))
    job = b.submit_auto([1, 2, 3], 1, audit_rate=0)
    assert job.plan and job.blocks == [(0, 12), (12, 24)], job.plan
    assert job.assigned[0] == "fast0", job.assigned
    first = job.assigned[1]
    assert fake_complete(b, "fast0")["accepted"]
    assert len(job.records) == 1
    # assigned head miner dies (never polls); timeout sweep must
    # resume block 1 from dual cache on the backup, no recompute
    # of block 0
    time.sleep(0.08)
    b._sweep()
    assert job.resume_events, "no resume event"
    ev = job.resume_events[-1]
    assert ev["saved_blocks"] == 1 and ev["cached_bytes"] > 0, ev
    assert job.assigned[1] != first, (first, job.assigned)
    assert len(job.records) == 1            # block 0 not redone
    assert fake_complete(b, job.assigned[1])["accepted"]
    assert job.status == "done" and job.tokens[-1] == 42
    # profile observed on real path
    assert b.miners["fast0"].profile.samples == 1
    assert b.miners[first].profile.failures == 1
    print("gateway auto+resume ok", job.plan["blocks"],
          job.resume_events, "settlements", job.settlements)

def test_last_stage_pricing_split():
    w = [("o0", PS.block_weight(8, embed=True)),
         ("o1", PS.block_weight(8)),
         ("o2", PS.block_weight(8, head=True))]
    shares = PS.split_payment(6000, w)
    assert sum(shares.values()) == 6000
    assert shares["o2"] > shares["o0"] > shares["o1"], shares
    print("pricing split ok", w, shares)

def test_eplb_replication():
    loads = {f"e{i}": int(10000 / (i + 1) ** 0.9)
             for i in range(64)}
    r = PS.plan_expert_replicas(
        loads, {f"m{i}": 12 for i in range(8)}, budget=96)
    assert r["balancedness_after"] > r["balancedness_before"]
    assert r["copies"]["e0"] > r["copies"]["e63"]
    assert sum(r["copies"].values()) == 96
    assert PS.route_expert("e0", r["placement"]) is not None
    print("eplb ok", r["balancedness_before"], "->",
          r["balancedness_after"], "e0 copies", r["copies"]["e0"])

if __name__ == "__main__":
    test_declared_caps_and_measured_dominates()
    test_plan_two_stage_picks_fast_near()
    test_recommend_ranges_asymmetric()
    test_dual_cache_resume_unit()
    test_gateway_auto_and_resume_after_miner_loss()
    test_last_stage_pricing_split()
    test_eplb_replication()
    print("ALL PASS (7 tests)")
