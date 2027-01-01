"""Batch5 residual: H4 owner signature (canary/re-register/prefetch tests removed with the whole-model lane 2027-01-01)."""
import os, sys, time
os.environ.setdefault("CIN_ALLOW_ANON", "1")
sys.path.insert(0, ".")
import cin.gateway as gw
from cin.chain import Keypair

def test_owner_signature():
    kp = Keypair(b"\x07" * 32)
    owner = kp.account.hex()
    ts = int(time.time())
    msg = f"ALKAID-MINER-REGISTER-v1|{owner}|m1|{ts}".encode()
    d = {"id": "m1", "owner": owner, "owner_ts": ts,
         "owner_sig": kp.sign(msg).hex()}
    assert gw._check_owner_signature(d) is None
    bad = {**d, "owner_sig": Keypair(b"\x08" * 32).sign(msg).hex()}
    assert gw._check_owner_signature(bad) is not None
    stale = {**d, "owner_ts": ts - 10000}
    assert gw._check_owner_signature(stale) is not None
    print("PASS owner signature")

if __name__ == "__main__":
    test_owner_signature()
    print("all batch5 tests pass")
