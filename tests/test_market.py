"""Market: order-book normalization (incl. legacy RPC compat),
trade history, pluggable payment channel interface (disabled),
buy-intent validation with zero side effects."""
import os, sys
os.environ.setdefault("CIN_ALLOW_ANON", "1")
sys.path.insert(0, ".")
from cin import market

SELLER = "aa" * 32
BUYER = "bb" * 32

def test_normalize_new_fields_sorted_floor_total():
    raw = {"orders": [
        {"order_id": 2, "seller": SELLER, "amount_micro": 2_000_000,
         "price_micro_per_acu": 40_000_000},
        {"order_id": 1, "seller": SELLER, "amount_micro": 500_000,
         "price_micro_per_acu": 34_000_000}],
        "floor_price_micro_per_acu": 34_000_000}
    book = market.normalize_orderbook(raw)
    assert [o["order_id"] for o in book["orders"]] == [1, 2]
    assert book["floor_price_micro_per_acu"] == 34_000_000
    assert book["orders"][0]["total_quote_micro"] == 17_000_000
    assert "reference" not in str(book)
    print("PASS normalize new fields")

def test_normalize_legacy_fields_scaled_and_anchor_dropped():
    # node predating the rename: milli field + reference anchor
    raw = {"orders": [{"order_id": 1, "seller": SELLER,
                       "amount_micro": 1_000_000,
                       "price_energy_milli_per_acu": 10_000}],
           "floor_price_energy_milli_per_acu": 10_000,
           "reference_energy_per_acu": 10}
    book = market.normalize_orderbook(raw)
    assert book["orders"][0]["price_micro_per_acu"] == 10_000_000
    assert book["floor_price_micro_per_acu"] == 10_000_000
    assert "energy" not in str(book), book
    print("PASS legacy normalization, anchor dropped")

def test_normalize_empty_and_trades():
    book = market.normalize_orderbook({"orders": []})
    assert book["floor_price_micro_per_acu"] is None
    t = market.normalize_trades({"trades": [
        {"order_id": 1, "seller": SELLER, "buyer": BUYER,
         "amount_micro": 2000, "price_micro_per_acu": 34_000_000,
         "height": 123}]})
    assert t["last_price_micro_per_acu"] == 34_000_000
    assert market.normalize_trades({})["last_price_micro_per_acu"] is None
    print("PASS empty book / trades")

def test_channels_disabled_and_unknown_provider_stays_disabled():
    pub = market.channels_public(env={})
    assert pub["channels"][0]["channel"] == "none"
    assert pub["channels"][0]["configured"] is False
    assert pub["channels"][0]["collects_payment"] is False
    # naming a provider without an implementation must not pretend
    pub2 = market.channels_public(env={"ALKAID_PAYMENT_CHANNELS": "usdt-x"})
    assert pub2["channels"][0]["configured"] is False
    assert pub2["channels"][0]["collects_payment"] is False
    ch = market.DisabledChannel()
    st = ch.verify_payment("whatever")
    assert st.state == "not_configured"
    print("PASS channels disabled")

def test_buy_intent_happy_and_validation():
    book = market.normalize_orderbook({"orders": [
        {"order_id": 5, "seller": SELLER, "amount_micro": 1_000_000,
         "price_micro_per_acu": 34_000_000}]})
    code, p = market.buy_intent(book, 5, BUYER, env={})
    assert code == 200 and p["status"].startswith("awaiting_offchain")
    assert p["invoice"]["amount_quote_micro"] == 34_000_000
    assert p["invoice"]["pay_to"] == ""  # nothing invented/collected
    assert p["channel"]["collects_payment"] is False
    assert "does not reserve" in p["note"]
    # validation paths
    assert market.buy_intent(book, 99, BUYER, env={})[0] == 404
    assert market.buy_intent(book, 5, "not-hex", env={})[0] == 400
    assert market.buy_intent(book, 5, SELLER, env={})[0] == 400
    assert market.buy_intent(book, "5", BUYER, env={})[0] == 400
    assert market.buy_intent(book, 5, BUYER, "nope", env={})[0] == 400
    print("PASS buy intent")

if __name__ == "__main__":
    test_normalize_new_fields_sorted_floor_total()
    test_normalize_legacy_fields_scaled_and_anchor_dropped()
    test_normalize_empty_and_trades()
    test_channels_disabled_and_unknown_provider_stays_disabled()
    test_buy_intent_happy_and_validation()
    print("all market tests pass")
