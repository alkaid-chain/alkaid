"""Delivery-latency bench: serial audit (pre-async backup module)
vs async optimistic audit (current). Simulated miners: every task
(block or audit recompute) takes COMPUTE_S; audit_all=True, so in
the serial design every block waits for its audit before the
pipeline advances, in the async design audits run in parallel and
only settlement waits. Run: python3 tests/bench_async_audit.py"""
import base64, importlib.util, os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cin import shard as S
from cin.shard_gateway import ShardBook as AsyncBook

COMPUTE_S = 0.15
BLOCKS = [[0, 8], [8, 16], [16, 24]]
STEPS = 4
N_MINERS = 8

def load_old():
    path = os.path.join(os.path.dirname(__file__), "..", "cin",
                        "shard_gateway.py.bak-20270101-async")
    loader = importlib.machinery.SourceFileLoader("cin.old_sg", path)
    spec = importlib.util.spec_from_loader("cin.old_sg", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cin.old_sg"] = mod
    spec.loader.exec_module(mod)
    return mod.ShardBook

def run(Book, label):
    b = Book(reference_cache="/nonexistent")
    for i in range(N_MINERS):
        b.register(f"m{i}", f"o{i}", BLOCKS, True, True)
    stop = threading.Event()
    def worker(mid):
        while not stop.is_set():
            task = b.poll(mid)
            if not task:
                time.sleep(0.005)
                continue
            time.sleep(COMPUTE_S)  # compute / audit recompute
            if task["head"]:
                b.complete(mid, task["job_id"], task["step"],
                           task["block_idx"], next_token=42,
                           logits_hash="ab" * 32,
                           audit=task["kind"] != "shard")
            else:
                n = task["T"] * S.iface_bytes_per_token(task["bits"])
                b.complete(mid, task["job_id"], task["step"],
                           task["block_idx"],
                           output_b64=base64.b64encode(
                               b"\x01" * n).decode(),
                           audit=task["kind"] != "shard")
    threads = [threading.Thread(target=worker, args=(f"m{i}",),
                                 daemon=True)
               for i in range(N_MINERS)]
    for t in threads:
        t.start()
    t0 = time.time()
    job = b.submit([1, 2, 3], STEPS, BLOCKS, audit_all=True)
    b.wait(job, timeout=60)
    delivery = time.time() - t0
    # settlement: serial settles at delivery; async after audits pass
    settle_deadline = time.time() + 30
    while not job.settlements and time.time() < settle_deadline:
        time.sleep(0.02)
    settle = time.time() - t0
    stop.set()
    print(f"{label}: status={job.status} valid="
          f"{getattr(job, 'valid', True)} delivery={delivery:.2f}s "
          f"settled={settle:.2f}s audits={len(job.audits)}")
    return delivery, settle

if __name__ == "__main__":
    print(f"blocks={len(BLOCKS)} steps={STEPS} miners={N_MINERS} "
          f"compute/task={COMPUTE_S}s audit_all=True")
    old_d, old_s = run(load_old(), "serial-audit (old)")
    new_d, new_s = run(AsyncBook, "async-audit  (new)")
    print(f"delivery speedup: {old_d/new_d:.2f}x "
          f"({old_d:.2f}s -> {new_d:.2f}s, "
          f"-{(1-new_d/old_d)*100:.0f}%)")
