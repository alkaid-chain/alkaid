"""Impl 5: opML-style fraud-proof dispute (bisection + 1-step
arbitration). Scenarios: honest miner / cheating miner / false
challenge （诬告） / non-response / bad proof. Bounty from slash,
conservation, zero standing cost."""
import hashlib, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import audit_params as AP
from cin.fraud_proof import (Trace, Dispute, expected_rounds,
                             merkle_root, merkle_proof, merkle_verify,
                             trace_from_job_records)

GAIN = 100            # micro per segment
BOND = AP.required_bond_micro(GAIN)   # 50_000 = m*G


def honest_state(seg, inp):
    return hashlib.sha256(f"{inp}|seg{seg}".encode()).hexdigest()


def make_trace(n, cheat_at=None, owners=None):
    states = ["input-commitment"]
    for i in range(n):
        out = honest_state(i, states[-1])
        if cheat_at is not None and i == cheat_at:
            out = hashlib.sha256(b"garbage").hexdigest()
        states.append(out)
    owners = owners or ["minerA"] * n
    return Trace(states, owners, [GAIN] * n), states


def honest_states(n):
    states = ["input-commitment"]
    for i in range(n):
        states.append(honest_state(i, states[-1]))
    return states


def test_merkle():
    leaves = [f"s{i}" for i in range(37)]
    root = merkle_root(leaves)
    for i in (0, 1, 17, 36):
        assert merkle_verify(root, leaves[i], i,
                             merkle_proof(leaves, i))
        assert not merkle_verify(root, "evil", i,
                                 merkle_proof(leaves, i))
    print("merkle ok")


def test_cheating_miner_slashed_bounty_from_slash():
    n, cheat = 96, 57   # 32 steps x 3 blocks shape
    owners = [["minerA", "minerB", "minerC"][i % 3] for i in range(n)]
    trace, _ = make_trace(n, cheat_at=cheat, owners=owners)
    d = Dispute(trace, honest_states(n),
                {o: BOND for o in set(owners)}, honest_state)
    out = d.run()
    assert out["verdict"] == "challenger", out
    assert out["segment"] == cheat, out          # first divergence
    assert out["owner"] == owners[cheat]
    assert out["rounds"] <= expected_rounds(n) == 7, out
    assert out["recomputes"] == 1                # ONE segment only
    assert out["slash_micro"] == BOND == 500 * GAIN
    assert out["bounty_micro"] == BOND // 2      # from slash
    assert out["buyer_comp_micro"] == BOND - BOND // 2
    assert out["challenge_bond_returned"] == out["challenge_bond_micro"]
    assert out["burned_micro"] == 0
    # conservation: slash split + bond returned, nothing minted
    assert out["bounty_micro"] + out["buyer_comp_micro"] == \
        out["slash_micro"]
    print("cheat slashed ok", out["rounds"], "rounds")


def test_honest_miner_false_challenge_forfeits():
    n = 96
    trace, states = make_trace(n)                # honest
    lying = honest_states(n)
    lying[-1] = hashlib.sha256(b"lie").hexdigest()
    # challenger fabricates divergence from segment 10 onward
    for i in range(11, n + 1):
        lying[i] = hashlib.sha256(f"lie{i}".encode()).hexdigest()
    d = Dispute(trace, lying, {"minerA": BOND}, honest_state)
    out = d.run()
    assert out["verdict"] == "miner", out
    assert out["segment"] == 10, out
    assert out["slash_micro"] == 0 and out["bounty_micro"] == 0
    cb = out["challenge_bond_micro"]
    assert cb == AP.challenge_bond_micro(GAIN)
    assert out["miner_comp_micro"] + out["burned_micro"] == cb
    assert out["recomputes"] == 1
    print("false challenge forfeits ok")


def test_agreeing_final_state_is_false_challenge():
    trace, states = make_trace(24)
    d = Dispute(trace, list(states), {"minerA": BOND}, honest_state)
    out = d.run()
    assert out["verdict"] == "miner" and out["rounds"] == 0
    assert out["recomputes"] == 0
    assert out["miner_comp_micro"] + out["burned_micro"] == \
        out["challenge_bond_micro"]
    print("agreeing final ok")


def test_nonresponse_and_bad_proof_lose():
    n = 64
    trace, _ = make_trace(n, cheat_at=5)
    out = Dispute(trace, honest_states(n), {"minerA": BOND},
                  honest_state).run(miner_silent=True)
    assert out["verdict"] == "challenger" and "non-response" in \
        out["reason"] and out["slash_micro"] == BOND
    out = Dispute(trace, honest_states(n), {"minerA": BOND},
                  honest_state).run(miner_bad_proof=True)
    assert out["verdict"] == "challenger" and "Merkle" in out["reason"]
    out = Dispute(trace, honest_states(n), {"minerA": BOND},
                  honest_state).run(challenger_silent=True)
    assert out["verdict"] == "miner" and "non-response" in out["reason"]
    print("non-response/bad-proof ok")


def test_zero_bond_spot_cannot_be_slashed():
    # stated ceiling: fraud proof proves the cheat but m=0
    trace, _ = make_trace(24, cheat_at=3)
    out = Dispute(trace, honest_states(24), {"minerA": 0},
                  honest_state).run()
    assert out["verdict"] == "challenger" and out["segment"] == 3
    assert out["slash_micro"] == 0 and out["bounty_micro"] == 0
    print("spot m=0 ceiling in dispute ok")


def test_rounds_scale_log():
    for n in (1, 2, 3, 24, 96, 1000, 100_000):
        cheat = n - 1
        trace, _ = make_trace(n, cheat_at=cheat)
        out = Dispute(trace, honest_states(n), {"minerA": BOND},
                      honest_state).run()
        assert out["segment"] == cheat, (n, out)
        assert out["rounds"] <= expected_rounds(n), (n, out)
        assert out["recomputes"] == 1
    print("log rounds ok")


def test_trace_from_records_adapter():
    recs = [{"step": s, "block_idx": b, "output_hash": f"h{s}-{b}",
             "owner": f"o{b}"} for s in range(2) for b in range(3)]
    t = trace_from_job_records(list(reversed(recs)), "in")
    assert t.n == 6 and t.states[1] == "h0-0" and t.owners[1] == "o1"
    print("records adapter ok")


if __name__ == "__main__":
    test_merkle()
    test_cheating_miner_slashed_bounty_from_slash()
    test_honest_miner_false_challenge_forfeits()
    test_agreeing_final_state_is_false_challenge()
    test_nonresponse_and_bad_proof_lose()
    test_zero_bond_spot_cannot_be_slashed()
    test_rounds_scale_log()
    test_trace_from_records_adapter()
    print("ALL PASS (8 tests)")
