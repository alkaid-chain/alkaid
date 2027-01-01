"""Shard miner config/token/backoff tests (whole-model lane removed
2027-01-01; engine/mock/health-check tests went with it)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin.miner import Backoff, ensure_miner_token, load_config


def test_config_env_and_file_precedence():
    env = {"CIN_GATEWAY": "http://gw:8790/", "CIN_OWNER": "env-owner",
           "CIN_SHARD_LAYERS": "8:16"}
    c = load_config([], env=env)
    assert c.gateway == "http://gw:8790" and c.owner == "env-owner"
    assert c.shard_layers == "8:16" and c.shard is True
    assert c.models == ["minicpm5-1b-shard"]
    c = load_config(["--owner", "cli"], env=env)          # CLI beats env
    assert c.owner == "cli"


def test_config_file(tmp_path=None):
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    p = os.path.join(str(d), "miner.json")
    with open(p, "w") as f:
        json.dump({"gateway": "http://gw", "owner": "file-owner",
                   "shard_layers": "0:8", "shard_cache": "sc"}, f)
    c = load_config(["--config", p], env={})
    assert c.owner == "file-owner" and c.shard_layers == "0:8"
    assert c.shard_cache == "sc"


def test_backoff_grows_and_resets():
    b = Backoff(base=1.0, cap=60.0, rng=lambda: 1.0)
    assert [b.next() for _ in range(3)] == [1.0, 2.0, 4.0]
    b.reset()
    assert b.next() == 1.0


def test_token_autogenerate_and_persist(tmp_path=None):
    import tempfile, types
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), ".alkaid-miner-token")
    cfg = types.SimpleNamespace(token=None, token_file=path)
    tok = ensure_miner_token(cfg, log=lambda *a: None)
    assert tok and open(path).read().strip() == tok
    assert oct(os.stat(path).st_mode)[-3:] == "600"
    cfg2 = types.SimpleNamespace(token=None, token_file=path)
    assert ensure_miner_token(cfg2, log=lambda *a: None) == tok  # reuse
    cfg3 = types.SimpleNamespace(token="preset", token_file=path)
    assert ensure_miner_token(cfg3, log=lambda *a: None) == "preset"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
