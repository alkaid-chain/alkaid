"""Gateway persistence: SQLite snapshot of Network state (stdlib only).

Saves ledger (balances + log), miners (reputation/counters), tasks,
network counters, per-miner RED metrics and miner-token bindings, so a
gateway restart loses nothing. Core adjudication logic is untouched --
this only serializes the state core already maintains.

Restore semantics:
- balances/reputation/counters: exact
- pending tasks: back in the pool
- assigned tasks: leases are void after restart -> back to pending
  (miners re-register and re-poll; hedge copies collapse to one)
- done/audited tasks: kept with paid flag, so a replayed completion
  after restart is still a duplicate, never double-paid
- canary tasks in flight: dropped (disposable audit tasks)
"""
import json, os, sqlite3, threading, time
from dataclasses import asdict
from .core import Miner, Task

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS ledger_bal (user TEXT PRIMARY KEY, micro INTEGER);
CREATE TABLE IF NOT EXISTS ledger_log (ts REAL, user TEXT, amount REAL, why TEXT);
CREATE TABLE IF NOT EXISTS miners (id TEXT PRIMARY KEY, data TEXT);
CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, data TEXT);
CREATE TABLE IF NOT EXISTS token_bindings (owner TEXT PRIMARY KEY, token_hash TEXT);
"""

class Store:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def save(self, net, red=None, abandoned=0, token_bindings=None):
        """Full snapshot in one transaction. State is small (miners/tasks
        in the hundreds); snapshot beats incremental diffing for safety."""
        with self._lock, self._db:
            db = self._db
            db.execute("DELETE FROM ledger_bal")
            db.executemany("INSERT INTO ledger_bal VALUES (?,?)",
                           list(net.ledger.bal.items()))
            db.execute("DELETE FROM ledger_log")
            db.executemany("INSERT INTO ledger_log VALUES (?,?,?,?)",
                           net.ledger.log)
            db.execute("DELETE FROM miners")
            db.executemany("INSERT INTO miners VALUES (?,?)",
                           [(m.id, json.dumps(asdict(m)))
                            for m in net.miners.values()])
            db.execute("DELETE FROM tasks")
            db.executemany("INSERT INTO tasks VALUES (?,?)",
                           [(t.id, json.dumps(asdict(t)))
                            for t in net.tasks.values()])
            counters = {k: getattr(net, k) for k in (
                "reclaimed", "hedged", "duplicates", "tax_assessed",
                "tax_burned", "hedge_tax_burned", "online_rewards",
                "online_reward_credits_paid", "_n")}
            counters["_owner_last_online_reward"] = \
                net._owner_last_online_reward
            meta = {"counters": counters, "red": red or {},
                    "abandoned": abandoned, "saved_at": time.time()}
            db.execute("INSERT OR REPLACE INTO meta VALUES ('state', ?)",
                       (json.dumps(meta),))
            if token_bindings is not None:
                db.execute("DELETE FROM token_bindings")
                db.executemany("INSERT INTO token_bindings VALUES (?,?)",
                               list(token_bindings.items()))

    def load(self, net):
        """Restore into an existing Network. Returns (red, abandoned,
        token_bindings) or None if the store is empty/fresh."""
        with self._lock:
            db = self._db
            row = db.execute(
                "SELECT v FROM meta WHERE k='state'").fetchone()
            if row is None:
                return None
            meta = json.loads(row[0])
            net.ledger.bal = dict(db.execute(
                "SELECT user, micro FROM ledger_bal"))
            net.ledger.log = [tuple(r) for r in db.execute(
                "SELECT ts, user, amount, why FROM ledger_log ORDER BY rowid")]
            net.miners = {}
            for mid, data in db.execute("SELECT id, data FROM miners"):
                m = Miner(**json.loads(data))
                m.queue = 0            # leases void; queue rebuilt by poll
                net.miners[mid] = m
            net.tasks = {}
            for tid, data in db.execute("SELECT id, data FROM tasks"):
                t = Task(**json.loads(data))
                if t.kind == "canary" and t.status not in (
                        "audited-ok", "audited-fail"):
                    continue           # in-flight audit task: disposable
                if t.status == "assigned":
                    t.status = "pending"; t.assignments = {}
                    t.miner_id = ""; t.assigned_at = 0.0; t.expected_s = 0.0
                net.tasks[tid] = t
            c = meta.get("counters", {})
            for k, v in c.items():
                if k == "_owner_last_online_reward":
                    net._owner_last_online_reward = dict(v)
                elif hasattr(net, k):
                    setattr(net, k, v)
            bindings = dict(db.execute(
                "SELECT owner, token_hash FROM token_bindings"))
            return meta.get("red", {}), meta.get("abandoned", 0), bindings

    def close(self):
        with self._lock:
            self._db.close()
