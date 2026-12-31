import sys, threading, time
sys.path.insert(0, ".")
from cin.core import Network, Miner
from cin.lease import LeaseBook, rent_factor, PARAMS

T0 = 1_000_000.0

def mk(net, mid, owner):
    m = net.register(Miner(mid, owner, "RTX 3090", 24, ["minicpm5-1b"]))
    m.last_seen = T0
    return m

def book_with_contracts(net, specs, pool=10**9):
    """specs: [(miner_id, owner, units)] -> (book, [contracts])"""
    book = LeaseBook(store_path=None, stable_pool_micro=pool)
    contracts = []
    for mid, owner, units in specs:
        mk(net, mid, owner)
        o = book.publish_offer(mid, owner, "minicpm5-1b", units,
                               price_micro_per_hour=36000, bond_micro=50000,
                               window_start=T0, window_end=T0 + 3600, now=T0)
        contracts.append(book.accept_offer(o.id, now=T0, stake_checker=lambda owner: 10**9))
    return book, contracts

def run_probe_round(book, net, engine_locks, unit_s=0.2):
    """Simulate miners executing probe tasks. engine_locks: miner_id ->
    threading.Lock of the physical engine behind that wallet. Two wallets
    sharing one lock = one GPU serializing; distinct locks = two GPUs.
    Returns {contract_id: (passed, sent)}."""
    made = book.make_probe_round(net, now=time.time())
    results = {}
    def work(item):
        lock = engine_locks[item["miner_id"]]
        t0 = time.time()
        with lock:                      # physical engine: one stream at a time
            time.sleep(unit_s)
        elapsed = time.time() - t0
        r = book.record_probe_result(item["task_id"], True, elapsed)
        results.setdefault(item["contract_id"], []).append(r["passed"])
    threads = [threading.Thread(target=work, args=(it,)) for it in made]
    for th in threads: th.start()
    for th in threads: th.join()
    return {cid: (sum(v), len(v)) for cid, v in results.items()}

def test_rent_factor_curve():
    assert rent_factor(0.995) == (1.0, 0.0, False)
    f, slash, demote = rent_factor(0.97)      # 2% missing -> -10%
    assert abs(f - 0.90) < 1e-9 and slash == 0 and not demote
    f, _, _ = rent_factor(0.95)               # 4% missing -> -20%
    assert abs(f - 0.80) < 1e-9
    f, _, demote = rent_factor(0.92)          # spot rate band
    assert f == PARAMS["spot_discount"] and not demote
    f, slash, demote = rent_factor(0.85)      # below floor: slash + demote
    assert f == 0.0 and slash == PARAMS["bond_slash_frac"] and demote
    f, slash, demote = rent_factor(1.0, cheating=True)
    assert f == 0.0 and demote

def test_stable_pool_cap_blocks_idle_leases():
    net = Network(audit_rate=0.0001)
    book, _ = book_with_contracts(net, [], pool=0)   # no buyer purchased
    mk(net, "m1", "alice")
    o = book.publish_offer("m1", "alice", "minicpm5-1b", 4, 36000, 50000,
                           T0, T0 + 3600, now=T0)
    try:
        book.accept_offer(o.id, now=T0, stake_checker=lambda owner: 10**9)
        assert False, "lease signed with empty stable pool"
    except ValueError as e:
        assert "stable pool" in str(e)

def test_sybil_one_gpu_two_wallets_broken_by_simultaneous_probes():
    """One GPU, two wallets each claiming 2 units. Calibrated unit 0.2s,
    probe pass limit 2.5x = 0.5s. Serial engine: streams finish at
    0.2/0.4/0.6/0.8s -> half fail -> SLA 0.5 -> slash + demote."""
    net = Network(audit_rate=0.0001)
    book, contracts = book_with_contracts(
        net, [("m1", "wallet-a", 2), ("m2", "wallet-b", 2)])
    for c in contracts:
        book.calibrate(c.id, 0.2)
    shared = threading.Lock()          # ONE physical engine
    res = run_probe_round(book, net, {"m1": shared, "m2": shared})
    total_passed = sum(p for p, _ in res.values())
    total_sent = sum(s for _, s in res.values())
    assert total_sent == 4 and total_passed <= 2, res
    # whichever wallet's streams ran first may pass; the pair as a whole
    # cannot both collect full rent: total pay <= one honest contract,
    # and at least one bond is slashed. Sybil gain <= 0 vs one wallet.
    outs = [book.settle_window(c.id, now=T0 + 3600) for c in contracts]
    assert sum(o["pay_micro"] for o in outs) <= 36000, outs
    assert sum(o["bond_slashed_micro"] for o in outs) >= 25000, outs
    assert any(o["demoted_to_spot"] for o in outs), outs

def test_two_real_gpus_pass_simultaneous_probes():
    """Two GPUs, each wallet 2 units but engine batches: streams run in
    parallel (distinct locks, and per-engine concurrency via no lock
    contention across wallets). Each stream ~unit time -> all pass."""
    net = Network(audit_rate=0.0001)
    book, contracts = book_with_contracts(
        net, [("m1", "wallet-a", 2), ("m2", "wallet-b", 2)])
    for c in contracts:
        book.calibrate(c.id, 0.2)
    # real batching engine: concurrent streams share throughput, each
    # stream takes ~1.5x single time, still inside 2.5x factor.
    # Model as: no serialization lock, sleep 0.3 per stream in parallel.
    made = book.make_probe_round(net, now=time.time())
    def work(item):
        t0 = time.time(); time.sleep(0.3)
        book.record_probe_result(item["task_id"], True, time.time() - t0)
    ths = [threading.Thread(target=work, args=(it,)) for it in made]
    for th in ths: th.start()
    for th in ths: th.join()
    for c in contracts:
        assert c.probes_passed == c.probes_sent == 2
        assert c.sla() == 1.0
        out = book.settle_window(c.id, now=T0 + 3600)
        assert out["pay_micro"] == 36000 and out["rent_factor"] == 1.0
        assert out["bond_slashed_micro"] == 0

def test_settle_requires_probe_round():
    net = Network(audit_rate=0.0001)
    book, contracts = book_with_contracts(net, [("m1", "alice", 1)])
    try:
        book.settle_window(contracts[0].id, now=T0 + 3600)
        assert False
    except ValueError as e:
        assert "probe" in str(e)

def test_probe_timeout_counts_failed():
    net = Network(audit_rate=0.0001)
    book, contracts = book_with_contracts(net, [("m1", "alice", 2)])
    book.make_probe_round(net, now=T0)
    failed = book.sweep_probe_timeouts(net, now=T0 + PARAMS["probe_timeout_s"] + 1)
    assert len(failed) == 2
    assert contracts[0].probes_passed == 0 and contracts[0].sla() == 0.0

if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("all lease tests pass")
