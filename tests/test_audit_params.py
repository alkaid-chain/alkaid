"""Impl 4: audit parameter operating point (HARD-METRICS 指标三).

p=0.5%, f=1, m=500 => cost 0.5% (<1%), cheat EV -1.5G bonded;
spot zero-stake m=0 ceiling + low-price-only gate in gateway.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import audit_params as AP
from cin.shard_gateway import ShardBook


def test_operating_point():
    assert AP.P_AUDIT == 0.005 and AP.F_LEAF == 1.0
    assert AP.M_SLASH == 500
    assert AP.audit_cost_frac() == 0.005 < 0.01
    assert AP.ev_cheat_per_g() == -1.5
    assert AP.required_m() == 200  # m>200 at p=0.5%; m>100 for <1%
    assert AP.validate()
    # old point: p=25% gateway default cost 25%; m=20 floor 5%
    assert AP.audit_cost_frac(p=0.25) == 0.25
    assert AP.ev_cheat_per_g(p=0.005, m=20) > 0  # m=20 cheats pay
    # cumulative detection for persistent cheating
    assert AP.cumulative_detect(0.005, 1000) > 0.99
    assert AP.cumulative_detect(0.005, 100) > 0.39
    print("operating point ok")


def test_validate_rejects_bad_params():
    for kw in (dict(p=0.02, m=500),      # cost 2% >= 1%
               dict(p=0.005, m=100),     # p*m=0.5 EV positive
               dict(p=0.005, m=200)):    # p*m=1 EV=0 not <0
        try:
            AP.validate(**kw); assert False, kw
        except ValueError:
            pass
    print("validate rejects ok")


def test_spot_ceiling_is_m0():
    # zero bond: EV=+G at every p<1 -- the stated ceiling
    for p in (0.005, 0.05, 0.5, 0.99):
        assert AP.ev_cheat_per_g(p=p, m=0) == 1.0
    tier, why = AP.classify(0, 100, AP.SPOT_MAX_JOB_GAIN_MICRO)
    assert tier == "spot" and "NOT" in why
    tier, _ = AP.classify(0, 100, AP.SPOT_MAX_JOB_GAIN_MICRO + 1)
    assert tier == "reject"
    # under-bonded is reported at its real m, never rounded up
    tier, why = AP.classify(10_000, 100, 5_000)  # m_eff=100
    assert tier == "spot" and "m_eff=100" in why
    tier, _ = AP.classify(50_000, 100, 999_999)
    assert tier == "bonded"
    assert AP.slash_micro(10_000, 100) == 10_000  # capped at bond
    assert AP.required_bond_micro(100) == 50_000
    print("spot ceiling ok")


def test_gateway_defaults_and_tier_gate():
    b = ShardBook(reference_cache="/nonexistent")
    b.register("m0", "owner0", [[0, 24]], True, True)
    job = b.submit([1, 2], 2, [[0, 24]])  # small job: spot ok
    assert job.audit_rate == AP.P_AUDIT == 0.005, job.audit_rate
    assert job.tiers["m0"]["tier"] == "spot"
    # force a high-gain job via price override env is process-wide;
    # instead directly verify gate arithmetic on a big share by
    # shrinking the ceiling temporarily
    old = AP.SPOT_MAX_JOB_GAIN_MICRO
    try:
        AP.SPOT_MAX_JOB_GAIN_MICRO = 1
        try:
            b.submit([1, 2], 2, [[0, 24]]); assert False
        except ValueError as e:
            assert "spot" in str(e) and "bonded" in str(e), e
        # bonded miner with enough bond passes the same job
        b2 = ShardBook(reference_cache="/nonexistent")
        b2.register("mb", "ownerb", [[0, 24]], True, True,
                    bond_contract_id=7, bond_micro=10_000_000)
        job2 = b2.submit([1, 2], 2, [[0, 24]])
        assert job2.tiers["mb"]["tier"] == "bonded"
    finally:
        AP.SPOT_MAX_JOB_GAIN_MICRO = old
    st = b.stats()
    assert st["audit_params"]["p"] == 0.005
    assert st["audit_params"]["m_slash"] == 500
    assert st["audit_params"]["cost_frac"] == 0.005
    print("gateway defaults + tier gate ok")


if __name__ == "__main__":
    test_operating_point()
    test_validate_rejects_bad_params()
    test_spot_ceiling_is_m0()
    test_gateway_defaults_and_tier_gate()
    print("ALL PASS (4 tests)")
