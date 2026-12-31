import sys; sys.path.insert(0, ".")
from cin.core import Network, Miner, estimate_price

T0 = 1_000_000.0

def mk(net, mid="m1", owner="alice"):
    m = net.register(Miner(mid, owner, "RTX 4090", 24, ["qwen3-32b-a3b"]))
    m.last_seen = T0
    return m

def stay_online(net, mid, start, seconds, step=10):
    t = start
    while t < start + seconds:
        t += step
        net.poll(mid, now=t)
    return t

# --- pricing by estimated duration ---
def test_quote_is_function_of_max_tokens_and_model():
    est_s, quote = estimate_price("qwen3-32b-a3b", 512)
    assert est_s == 512 / 25.0 and quote > 0.1
    _, bigger = estimate_price("qwen3-32b-a3b", 4096)
    _, slower = estimate_price("deepseek-v4.1-flash", 512)
    assert bigger > quote and slower > quote   # longer / slower model costs more

def test_settlement_capped_at_quote_long_output_farming():
    net = Network(audit_rate=0.0001); mk(net)
    t = net.submit("bob", "qwen3-32b-a3b", "hi", max_tokens=512, now=T0)
    g = net.poll("m1", now=T0)
    r = net.complete("m1", g["id"], "x" * 9999, 1_000_000, now=T0 + 1)
    assert r["accepted"] and r["capped"]
    assert abs(r["credits"] - t.quote_credits) < 0.001   # capped at quote, not 100.0
    assert net.ledger.balance("alice") < 0.21

def test_normal_output_paid_below_quote():
    net = Network(audit_rate=0.0001); mk(net)
    net.submit("bob", "qwen3-32b-a3b", "hi", now=T0)
    g = net.poll("m1", now=T0)
    r = net.complete("m1", g["id"], "hi", 1000, now=T0 + 1)
    assert r["accepted"] and not r["capped"] and r["credits"] == 0.1

# --- request tax ---
def test_request_tax_burned_from_requester():
    net = Network(audit_rate=0.0001); mk(net)
    net.ledger.credit("bob", 10, "seed")
    t = net.submit("bob", "qwen3-32b-a3b", "hi", now=T0)
    assert t.tax_burned > 0
    assert abs(net.ledger.balance("bob") - (10 - t.tax_burned)) < 1e-9
    s = net.stats()
    assert s["tax_burned"] == round(t.tax_burned, 6) and s["tax_assessed"] >= s["tax_burned"]

def test_tax_never_makes_balance_negative_and_spam_assessed():
    net = Network(audit_rate=0.0001); mk(net)
    for _ in range(50):
        net.submit("broke-spammer", "qwen3-32b-a3b", "spam", now=T0)
    assert net.ledger.balance("broke-spammer") == 0     # floored, not negative
    assert net.stats()["tax_assessed"] > 0.5             # every request assessed

def test_hedge_copy_burns_extra_tax():
    net = Network(audit_rate=0.0001); mk(net); mk(net, "m2", "carol")
    net.ledger.credit("bob", 10, "seed")
    t = net.submit("bob", "qwen3-32b-a3b", "hi", max_tokens=100, now=T0)
    tax1 = t.tax_burned
    net.poll("m1", now=T0)
    net.miners["m1"].last_seen = T0 + 3
    hedge = net.poll("m2", now=T0 + 3)                   # past expected 2s
    assert hedge["hedge"]
    assert t.tax_burned > tax1                           # copy burned again
    assert net.stats()["hedge_tax_burned"] > 0

# --- online reward ---
def test_online_reward_after_interval_for_qualified_miner():
    net = Network(audit_rate=0.0001, online_reward_interval_s=600); m = mk(net)
    m.done = 1                                           # real completion record
    stay_online(net, "m1", T0, 600)
    assert net.stats()["online_rewards"] == 1
    assert abs(net.ledger.balance("alice") - 0.01) < 1e-9

def test_pure_idle_polling_earns_nothing_and_banks_nothing():
    net = Network(audit_rate=0.0001, online_reward_interval_s=600); m = mk(net)
    stay_online(net, "m1", T0, 1800)                     # 30 min pure idle
    assert net.stats()["online_rewards"] == 0 and net.ledger.balance("alice") == 0
    m.done = 1                                           # qualifies only now;
    stay_online(net, "m1", T0 + 1800, 300)               # banked idle time must not pay
    assert net.stats()["online_rewards"] == 0

def test_canary_pass_qualifies_for_online_reward():
    net = Network(audit_rate=1.0, online_reward_interval_s=600); mk(net)
    g = net.poll("m1", now=T0)                           # canary
    ans = g["prompt"].split("Repeat exactly: ")[-1]
    assert net.complete("m1", g["id"], ans, 5, now=T0)["accepted"]
    net.miners["m1"].last_seen = T0
    stay_online(net, "m1", T0, 600)
    assert net.stats()["online_rewards"] >= 1

def test_offline_gap_resets_accumulation():
    net = Network(audit_rate=0.0001, online_reward_interval_s=600); m = mk(net)
    m.done = 1
    stay_online(net, "m1", T0, 500)
    net.poll("m1", now=T0 + 500 + 3600)                  # 1h offline gap
    stay_online(net, "m1", T0 + 4100, 500)
    assert net.stats()["online_rewards"] == 0            # flickering supply unpaid

def test_sybil_miners_same_owner_one_reward():
    net = Network(audit_rate=0.0001, online_reward_interval_s=600)
    for i in range(5):
        m = mk(net, f"m{i}", "alice"); m.done = 1
    for i in range(5):
        stay_online(net, f"m{i}", T0, 600)
    assert net.stats()["online_rewards"] == 1            # not 5x
    assert abs(net.ledger.balance("alice") - 0.01) < 1e-9

def test_poll_spam_does_not_accelerate_reward():
    net = Network(audit_rate=0.0001, online_reward_interval_s=600); m = mk(net)
    m.done = 1
    for i in range(10000):
        net.poll("m1", now=T0 + i * 0.01)                # 100s of spam polling
    assert net.stats()["online_rewards"] == 0            # time-based, not poll-count
