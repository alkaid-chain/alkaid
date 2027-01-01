"""External-miner report 2027-01-01 regressions:
- covers() exact-match stranded 0:24 miners from 0:8 blocks
- manual shard run 401'd: no token, no hint where one comes from
- single block 0:24 embed+head crashed in the stale miner pack
  (main already fixed; pack rebuilt from main, guarded here by
  checking compute_block branch order in source)
"""
import argparse, os, stat, sys
sys.path.insert(0, ".")

def test_covers_subblock_and_union():
    from cin.shard_gateway import ShardMiner
    m = ShardMiner("m1", "owner", [(0, 24)], True, True, None)
    assert m.covers(0, 8, True, False)
    assert m.covers(8, 16, False, False)
    assert m.covers(16, 24, False, True)
    assert m.covers(0, 24, True, True)
    m2 = ShardMiner("m2", "owner", [(0, 8), (8, 16)], True, False, None)
    assert m2.covers(0, 16, True, False)      # contiguous union
    assert not m2.covers(0, 24, True, True)   # head missing
    assert not m2.covers(4, 20, False, False) # gap past 16
    from cin.profile_sched import MinerProfile
    p = MinerProfile.from_declared("m3", ranges=[(0, 24)],
                                   embed=True, head=True)
    assert p.covers(0, 8, True, False)
    from cin.client import Peer
    peer = Peer("http://peer:1", {"owner": "o", "ranges": [[0, 24]],
                 "embed": True, "head": True}, "test")
    assert peer.covers(8, 16) and not peer.covers(8, 25)

def test_token_auto_generated_and_persisted(tmp_path):
    from cin.miner import ensure_miner_token
    f = tmp_path / ".alkaid-miner-token"
    cfg = argparse.Namespace(token=None, token_file=str(f))
    tok = ensure_miner_token(cfg, log=lambda *a: None)
    assert tok and f.read_text().strip() == tok
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
    cfg2 = argparse.Namespace(token=None, token_file=str(f))
    assert ensure_miner_token(cfg2, log=lambda *a: None) == tok
    cfg3 = argparse.Namespace(token="given", token_file=str(f))
    assert ensure_miner_token(cfg3) == "given"

def test_compute_block_head_before_embed():
    src = open("cin/miner.py").read()
    body = src[src.index("def compute_block"):]
    py = body[body.index('if engine == "python":'):]
    assert py.index('if task["head"]:') < py.index('elif task["embed"]:')

if __name__ == "__main__":
    import tempfile, pathlib
    test_covers_subblock_and_union(); print("PASS covers")
    with tempfile.TemporaryDirectory() as d:
        test_token_auto_generated_and_persisted(pathlib.Path(d))
    print("PASS token")
    test_compute_block_head_before_embed(); print("PASS embed+head")
