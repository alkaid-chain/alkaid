"""Local E2E for the decentralized client (not a unit test; run it):

  local alkaid-chain node (funded dev buyer, model 19 v3 registered
  with the integer-spec hash, 3 miners registered)
  + 3 shard miners in direct-serve mode (0:8 C engine, 8:16 Python,
    16:24 C engine; each also announces its endpoint to a local
    gateway directory, and the client discovers via that bootstrap)
  + cin.client serving 127.0.0.1 OpenAI API, audit-rate 1.0 with
    local reference recompute
  -> POST /v1/chat/completions (prompt token ids), escrow before
     dispatch, settle after hash-chain + audit verification
  -> generated tokens + hash-chain heads compared bit-identical
     against cin.shard.reference_generate; miner balances checked
     on-chain before/after. Buyer funds are local-chain dev funds
     (non-redeemable source); nothing touches production.

Usage: python3 tests/e2e_client_local.py [--max-tokens 2]
Needs: shard-cache/, alkaid-chain/target/release/alkaid-chain,
shard-c built (script builds shard_c_nodnnl into the tmp dir).
Prints a JSON summary; exit 0 only if every check passes.
"""
import argparse, hashlib, json, os, shutil, signal, subprocess, sys
import tempfile, time, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from cin import shard as S
from cin.chain import Buyer, Chain, Keypair, register_miner_tx, \
    register_model_tx
from cin.client import EXPECTED_SPEC_HASH

P2P, RPC_PORT, GW_PORT, CLIENT_PORT = 19101, 19102, 18790, 18791
MINER_PORTS = [18792, 18793, 18794]
RPC = f"http://127.0.0.1:{RPC_PORT}/"
PROMPT = [608, 4894, 304, 6918, 357]   # "The capital of France is"


def http(url, data=None, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_for(url, timeout=60, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"process exited early rc={proc.returncode}")
        try:
            return http(url, timeout=5)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"timeout waiting for {url}")


def write_key(path, seed):
    with open(path, "w") as f:
        f.write(seed.hex() + "\n")
    os.chmod(path, 0o600)
    return Keypair(seed).account.hex()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=2)
    args = ap.parse_args()
    chain_bin = os.path.join(
        ROOT, "alkaid-chain/target/release/alkaid-chain")
    cache = os.path.abspath(os.path.join(ROOT, "shard-cache"))
    assert os.path.exists(chain_bin), "build alkaid-chain first"
    assert os.path.exists(os.path.join(cache, "manifest.json"))
    tmp = tempfile.mkdtemp(prefix="alkaid-client-e2e-")
    procs = []
    logs = {}

    def spawn(name, cmd, env=None):
        log = open(os.path.join(tmp, name + ".log"), "w")
        logs[name] = log.name
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                             stderr=subprocess.STDOUT,
                             env={**os.environ, **(env or {})})
        procs.append(p)
        return p

    summary = {"tmp": tmp}
    try:
        # C engine (nodnnl) built from source, as install.sh does
        c_bin = os.path.join(tmp, "shard_c_nodnnl")
        t0 = time.time()
        subprocess.run(
            ["cc", "-O3", "-march=native", "-fopenmp", "-DCIN_NO_DNNL",
             os.path.join(ROOT, "shard-c/shard_c.c"), "-o", c_bin, "-lm"],
            check=True, capture_output=True, text=True)
        summary["c_build_s"] = round(time.time() - t0, 2)

        # keys: buyer = funded dev label; miners = random seeds
        buyer_seed = hashlib.sha256(b"client-e2e-buyer").digest()
        buyer_key = os.path.join(tmp, "buyer.key")
        buyer_acct = write_key(buyer_key, buyer_seed)
        miner_keys, miner_accts = [], []
        for i in range(3):
            kp_path = os.path.join(tmp, f"miner{i}.key")
            miner_accts.append(write_key(kp_path, os.urandom(32)))
            miner_keys.append(kp_path)

        # local chain
        node = spawn("chain", [
            chain_bin, "node", "--data", os.path.join(tmp, "chain-data"),
            "--seed", "validator-1", "--validators", "validator-1",
            "--fund", "client-e2e-buyer:10000000",
            "--p2p", f"127.0.0.1:{P2P}", "--rpc", f"127.0.0.1:{RPC_PORT}",
            "--block-ms", "200"],
            env={"ALKAID_RPC_WRITE_BURST": "1000",
                 "ALKAID_RPC_READ_BURST": "10000"})
        light = Chain(RPC, Keypair(b"\x01" * 32))
        for _ in range(60):
            try:
                height0 = light.call("alkaid_height")["height"]
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("local chain RPC never came up")
        summary["chain_height_start"] = height0

        # register model 19 v3 (spec hash) + 3 miners on local chain
        buyer = Buyer(RPC, key_path=buyer_key)
        # RegisterModel has no actor: chain requires validator signer
        validator_kp = Keypair(hashlib.sha256(b"validator-1").digest())
        Chain(RPC, validator_kp).submit(register_model_tx(
            19, 3, 1080632832, 1000, 0, 1, EXPECTED_SPEC_HASH))
        for i, kp_path in enumerate(miner_keys):
            seed = bytes.fromhex(open(kp_path).read().strip())
            mkp = Keypair(seed)
            Chain(RPC, mkp).submit(
                register_miner_tx(mkp.account, 0, 1))
        models = light.call("alkaid_models")["models"]
        assert any(m["model_id"] == 19 and m["version"] == 3
                   and m["weights_hash"] == EXPECTED_SPEC_HASH
                   for m in models), models
        def bal_stake(a):
            r = light.call("alkaid_balance", {"account": a})
            return r["balance"] + r["stake"]
        bal_before = {a: bal_stake(a) for a in miner_accts}
        buyer_before = buyer.balance()["balance"]

        # gateway directory (discovery only) + 3 direct-serve miners
        spawn("gateway", [sys.executable, "-m", "cin.gateway"],
              env={"CIN_PORT": str(GW_PORT), "CIN_STORE": "off",
                   "CIN_HOST": "127.0.0.1"})
        wait_for(f"http://127.0.0.1:{GW_PORT}/stats")
        ranges = ["0:8", "8:16", "16:24"]
        engines = ["c", "python", "c"]
        for i in range(3):
            env = {"CIN_SHARD_C_BIN": c_bin} if engines[i] == "c" else {}
            if engines[i] == "python":
                env["CIN_SHARD_C_BIN"] = ""
            spawn(f"miner{i}", [
                sys.executable, "-m", "cin.miner", "--shard",
                "--shard-serve", str(MINER_PORTS[i]),
                "--shard-host", "127.0.0.1",
                "--shard-endpoint", f"http://127.0.0.1:{MINER_PORTS[i]}",
                "--gateway", f"http://127.0.0.1:{GW_PORT}",
                "--owner", miner_accts[i], "--key-file", miner_keys[i],
                "--shard-layers", ranges[i], "--shard-cache", cache],
                env=env)
            info = wait_for(f"http://127.0.0.1:{MINER_PORTS[i]}/shard/info")
            assert info["owner"] == miner_accts[i], info
            assert info["spec_hash"] == EXPECTED_SPEC_HASH, info
        # wait until all 3 announced endpoints to the directory
        for _ in range(60):
            stats = http(f"http://127.0.0.1:{GW_PORT}/stats")
            announced = [m for m in stats.get("shard_miners", [])
                         if m.get("endpoint") and m.get("online")]
            if len(announced) >= 3:
                break
            time.sleep(0.5)
        assert len(announced) >= 3, stats.get("shard_miners")
        summary["announced_endpoints"] = [m["endpoint"]
                                          for m in announced]

        # decentralized client: discovery via bootstrap directory only
        spawn("client", [
            sys.executable, "-m", "cin.client", "serve",
            "--bootstrap", f"http://127.0.0.1:{GW_PORT}",
            "--rpc", RPC, "--key-file", buyer_key,
            "--audit-rate", "1.0", "--shard-cache", cache,
            "--port", str(CLIENT_PORT)])
        status = wait_for(f"http://127.0.0.1:{CLIENT_PORT}/alkaid/status")
        assert status["ok"], status
        assert status["model"]["spec_matches_chain"], status["model"]
        models_api = http(f"http://127.0.0.1:{CLIENT_PORT}/v1/models")
        assert models_api["data"][0]["id"] == "minicpm5-1b"

        t0 = time.time()
        resp = http(f"http://127.0.0.1:{CLIENT_PORT}/v1/chat/completions",
                    {"model": "minicpm5-1b",
                     "messages": [{"role": "user", "content": "ignored, "
                                   "tokens extension used"}],
                     "tokens": PROMPT,
                     "max_tokens": args.max_tokens}, timeout=900)
        summary["client_elapsed_s"] = round(time.time() - t0, 2)
        alk = resp["alkaid"]
        summary["generated_tokens"] = alk["generated_tokens"]
        summary["hash_chain_heads"] = alk["hash_chain_heads"]
        summary["pipeline"] = alk["pipeline"]
        summary["audits"] = alk["audits"]
        summary["payment"] = alk["payment"]
        assert all(a["ok"] for a in alk["audits"]), alk["audits"]
        assert alk["payment"]["settled"] is True
        assert len(alk["payment"]["settlements"]) == 3
        assert len(alk["payment"]["escrows"]) == 3

        # bit-identical vs integer reference
        t0 = time.time()
        ref_tokens, ref_heads = S.reference_generate(
            S.ShardWeights(cache), PROMPT, args.max_tokens,
            blocks=[(0, 8), (8, 16), (16, 24)])
        summary["reference_elapsed_s"] = round(time.time() - t0, 2)
        summary["reference_tokens"] = ref_tokens
        summary["reference_heads"] = ref_heads
        assert ref_tokens[len(PROMPT):] == alk["generated_tokens"], \
            (ref_tokens, alk["generated_tokens"])
        assert ref_heads == alk["hash_chain_heads"], \
            (ref_heads, alk["hash_chain_heads"])
        summary["bit_identical"] = True

        # on-chain balances: each miner gained its share minus
        # protocol fee/burn (85% to miner side per chain rules);
        # buyer spent exactly the escrowed total.
        # earnings auto-top-up stake first, so count balance+stake
        bal_after = {a: bal_stake(a) for a in miner_accts}
        summary["miner_balance_stake_after"] = {
            a: light.call("alkaid_balance", {"account": a})
            for a in miner_accts}
        buyer_after = buyer.balance()["balance"]
        summary["miner_balance_delta"] = {
            a: bal_after[a] - bal_before[a] for a in miner_accts}
        summary["buyer_balance_delta"] = buyer_after - buyer_before
        summary["chain_height_end"] = \
            light.call("alkaid_height")["height"]
        summary["chain_stats"] = light.call("alkaid_stats")
        total = alk["payment"]["total_micro"]
        assert buyer_before - buyer_after == total, \
            (buyer_before, buyer_after, total)
        assert all(d > 0 for d in
                   summary["miner_balance_delta"].values())
        summary["ok"] = True
        print(json.dumps(summary, indent=1, ensure_ascii=False))
        return 0
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in reversed(procs):
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
        if not summary.get("ok"):
            for name, path in logs.items():
                print(f"--- {name} log tail ---", file=sys.stderr)
                try:
                    print(open(path).read()[-2000:], file=sys.stderr)
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
