"""Jacobi / Lookahead whole-block parallel decoding (impl-2).

Exact, training-free parallel decoding for the shard pipeline.

Math.  Greedy generation of m tokens after a prompt is the lower-
triangular fixed-point system (Santilli et al., ACL 2023)

    y_i = F_i(y_{<i}),   F_i(prefix) = argmax logits after prompt+prefix

Jacobi iteration guesses the whole block g and evaluates every F_i
in ONE pipeline traversal (the guess rows travel through the blocks
together; causal attention makes position i's logits depend only on
rows <= i, so one pass over prompt+g yields p_i = F_i(g_{<i}) for
all i, plus the bonus p_m = F_m(g)):

    g <- (p_0, ..., p_{m-1})

Prefix-lock theorem: after k Jacobi iterations the first k tokens
are the true greedy tokens and never change again (induction:
iteration 1 sets g_1 = F_1(empty); if the first k-1 are true before
iteration k, it sets g_k = F_k(true prefix)).  So a block of m
converges in at most m passes, usually far fewer; convergence is
detected when g stops changing (a fixed point of a triangular
system is the greedy sequence).  No approximation anywhere: the
output is token-identical to serial greedy decoding, by
construction, for ANY initial guess and ANY refill heuristic.

Lookahead (Fu et al., ICML 2024) sliding-window form used by the
gateway: keep a guess window of W tokens ahead of the locked
prefix.  One pass over prompt+locked+guess gives p_0..p_W.  The
longest accepted prefix a (g_i == p_i for i < a) is true, and the
bonus token p_a is also true (it is F of a true prefix), so every
pass locks a+1 >= 1 tokens.  The window then slides and is
refilled from the Jacobi trajectory (p_{a+1}..p_W) and/or an
n-gram pool harvested from past trajectories.  Refill quality only
changes how many tokens lock per pass, never correctness.

Anderson acceleration: the discrete map g -> p has no linear
structure to mix (PAPERS.md sec.3), so Anderson is implemented as a
continuous *proposer*: soft guess embeddings X (m x H), map
G(X)_i = E_{softmax(logits_i)}[Emb] (expected embedding of the
distribution predicted for slot i, top-k truncated), Anderson
extrapolation on residuals R = G(X) - X over the last `depth`
iterates.  A proposer pass is NOT exact (soft rows are off-manifold
inputs), so every Anderson block is closed by one exact discrete
verification pass and prefix locking as above.  Exactness of the
final sequence therefore does not depend on Anderson at all; only
tokens-locked-per-pass does.

Oracles: anything with argmax_all(tokens) -> [argmax after each
prefix].  PythonOracle (in-process reference), COracle (shard-c
binary, bit-identical spec), and the gateway pipeline (shard_gateway
jacobi mode) all satisfy it.  Soft oracles additionally provide
soft_logits(prompt, X) and embed_float(tokens).
"""
import json, os, resource, subprocess, tempfile, time

import numpy as np

from . import shard as S


# ---------------------------------------------------------------- oracles
class PythonOracle:
    """In-process integer reference (cin.shard). Slow, exact."""

    def __init__(self, sw):
        self.sw = sw

    def logits_all(self, tokens):
        x = S.block_forward(self.sw, 0, S.LAYERS, None,
                            embed_tokens=list(tokens))
        _, lb = S.block_forward(self.sw, S.LAYERS, S.LAYERS, x,
                                head=True)
        return np.frombuffer(lb, dtype="<i8").reshape(len(tokens), -1)

    def argmax_all(self, tokens):
        return [int(v) for v in np.argmax(self.logits_all(tokens), axis=1)]

    def soft_logits(self, prompt, X):
        """Logits for the m guess slots: rows are prompt embeddings
        (exact) followed by soft rows X (float, spec fixed-point
        scale 1.0 = ONE).  Returns (m, vocab) int64 logits at
        positions len(prompt)-1 .. len(prompt)+m-2."""
        m = X.shape[0]
        rows = np.vstack([self.sw.embed_row(list(prompt)),
                          np.round(X * S.ONE).astype(np.int64)])
        x = S.block_forward(self.sw, 0, S.LAYERS, rows)
        _, lb = S.block_forward(self.sw, S.LAYERS, S.LAYERS, x,
                                head=True)
        lg = np.frombuffer(lb, dtype="<i8").reshape(len(rows), -1)
        return lg[len(prompt) - 1:len(prompt) + m - 1]

    def embed_float(self, tokens):
        return self.sw.embed_row(list(tokens)).astype(np.float64) / S.ONE


class COracle:
    """shard-c binary as a whole-model block (layers 0:24 + head).
    Bit-identical to PythonOracle (shard-c/test_align.py).  One
    subprocess per pass; logits come back via --logits-output."""

    def __init__(self, bin_path, cache_dir, threads=2):
        self.bin = bin_path
        self.cache = cache_dir
        self.env = dict(os.environ, CIN_THREADS=str(threads))
        self._embed = None

    def _run(self, args, T):
        with tempfile.TemporaryDirectory() as td:
            lg_path = os.path.join(td, "logits.bin")
            cmd = [self.bin, "block", "--cache", self.cache,
                   "--layers", f"0:{S.LAYERS}", "--bits", "32",
                   "--head", "--logits-output", lg_path] + args
            r = subprocess.run(cmd, capture_output=True, text=True,
                               env=self.env, timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(f"shard_c exit {r.returncode}: "
                                   f"{r.stderr.strip()[:300]}")
            return np.fromfile(lg_path, dtype="<i8").reshape(T, -1)

    def logits_all(self, tokens):
        toks = ",".join(str(int(t)) for t in tokens)
        return self._run(["--tokens", toks], len(tokens))

    def argmax_all(self, tokens):
        return [int(v) for v in np.argmax(self.logits_all(tokens), axis=1)]

    def soft_logits(self, prompt, X):
        m = X.shape[0]
        rows = np.vstack([self.embed_float(prompt), X])
        wire = S.iface_encode(
            np.round(rows * S.ONE).astype(np.int64), 32)
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.bin")
            with open(in_path, "wb") as f:
                f.write(wire)
            lg = self._run(["--input", in_path, "--T", str(len(rows))],
                           len(rows))
        return lg[len(prompt) - 1:len(prompt) + m - 1]

    def embed_float(self, tokens):
        if self._embed is None:
            self._embed = np.load(
                os.path.join(self.cache, "embed_bf16.npy"),
                mmap_mode="r")
        rows = self._embed[list(tokens)]
        w = (rows.astype(np.uint32) << 16).view(np.float32)
        return np.round(w.astype(np.float64) * S.ONE) / S.ONE


class CountingOracle:
    """Wrap an oracle; count passes / rows / wall seconds."""

    def __init__(self, inner):
        self.inner = inner
        self.passes = 0
        self.rows = 0
        self.wall_s = 0.0
        self.cpu_s = 0.0
        self.soft_passes = 0

    @staticmethod
    def _cpu():
        # self + reaped children (C oracle subprocesses).  CPU-seconds
        # are the stable compute measure on a quota-shared box where
        # wall time is dominated by other tenants.
        a = resource.getrusage(resource.RUSAGE_SELF)
        b = resource.getrusage(resource.RUSAGE_CHILDREN)
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

    def argmax_all(self, tokens):
        t0, c0 = time.time(), self._cpu()
        out = self.inner.argmax_all(tokens)
        self.wall_s += time.time() - t0
        self.cpu_s += self._cpu() - c0
        self.passes += 1
        self.rows += len(tokens)
        return out

    def soft_logits(self, prompt, X):
        t0, c0 = time.time(), self._cpu()
        out = self.inner.soft_logits(prompt, X)
        self.wall_s += time.time() - t0
        self.cpu_s += self._cpu() - c0
        self.passes += 1
        self.soft_passes += 1
        self.rows += len(prompt) + X.shape[0]
        return out

    def embed_float(self, tokens):
        return self.inner.embed_float(tokens)

    def stats(self):
        return {"passes": self.passes, "rows": self.rows,
                "wall_s": round(self.wall_s, 3),
                "cpu_s": round(self.cpu_s, 3),
                "soft_passes": self.soft_passes}


# ---------------------------------------------------------------- n-gram pool
class NGramPool:
    """Continuations harvested from Jacobi trajectories and locked
    text (Lookahead's n-gram pool).  Key = last up-to-(n-1) tokens,
    value = longest continuation seen after that key.  Lookup backs
    off to shorter keys."""

    def __init__(self, n=4, max_cont=32):
        self.n = n
        self.max_cont = max_cont
        self.pool = {}

    def harvest(self, seq):
        seq = list(seq)
        for i in range(len(seq)):
            cont = seq[i:i + self.max_cont]
            if not cont:
                continue
            for klen in range(1, self.n):
                if i - klen < 0:
                    break
                key = tuple(seq[i - klen:i])
                old = self.pool.get(key)
                if old is None or len(cont) > len(old):
                    self.pool[key] = cont

    def lookup(self, context, need):
        context = list(context)
        for klen in range(min(self.n - 1, len(context)), 0, -1):
            cont = self.pool.get(tuple(context[-klen:]))
            if cont:
                return list(cont[:need])
        return []


def _initial_guess(prompt, m, pool=None, init="pool"):
    if m <= 0:
        return []
    if init == "pool" and pool is not None:
        g = pool.lookup(prompt, m)
        if len(g) >= m:
            return g[:m]
        if g:
            return g + [g[-1]] * (m - len(g))
    if init == "prompt-copy" and len(prompt) >= 1:
        tail = list(prompt[-m:])
        while len(tail) < m:
            tail = tail + tail
        return tail[:m]
    return [prompt[-1]] * m


def _accepted(guess, preds):
    """Longest a with guess[i] == preds[i] for i < a.
    preds[i] = F_i(guess prefix); preds has len >= len(guess)."""
    a = 0
    while a < len(guess) and guess[a] == preds[a]:
        a += 1
    return a


# ---------------------------------------------------------------- serial
def serial_generate(oracle, prompt, n_new):
    """Baseline: one pipeline pass per token (current gateway
    protocol: full prefix through the pipeline every step)."""
    toks = list(prompt)
    hist = []
    for _ in range(n_new):
        preds = oracle.argmax_all(toks)
        toks.append(preds[-1])
        hist.append({"locked": 1, "rows": len(toks) - 1})
    return {"tokens": toks, "generated": toks[len(prompt):],
            "passes": n_new, "history": hist}


# ---------------------------------------------------------------- Jacobi block
def jacobi_block(oracle, prompt, m, pool=None, init="pool"):
    """Solve one block of m tokens by Jacobi fixed-point iteration.
    <= m passes guaranteed; stops early at a fixed point."""
    prompt = list(prompt)
    g = _initial_guess(prompt, m, pool, init)
    hist = []
    for k in range(1, m + 1):
        preds_all = oracle.argmax_all(prompt + g)
        p = preds_all[len(prompt) - 1:len(prompt) + m - 1]
        bonus = preds_all[len(prompt) + m - 1]
        a = _accepted(g, p)
        hist.append({"iter": k, "guess": list(g), "preds": list(p),
                     "accepted": a, "lockable": min(a + 1, m),
                     "rows": len(prompt) + m})
        if pool is not None:
            pool.harvest(prompt + g)
            pool.harvest(prompt + p)
        if p == g:
            return {"tokens": prompt + g, "generated": list(g),
                    "passes": k, "history": hist, "bonus": bonus,
                    "converged": "fixed-point"}
        g = list(p)
        if k == m:
            # prefix-lock theorem: first m are true after m iters
            return {"tokens": prompt + g, "generated": list(g),
                    "passes": k, "history": hist, "bonus": bonus,
                    "converged": "prefix-lock-bound"}
    raise AssertionError("unreachable")


def jacobi_generate(oracle, prompt, n_new, block=8, init="pool",
                    use_pool=True):
    toks = list(prompt)
    pool = NGramPool() if use_pool else None
    if pool is not None:
        pool.harvest(toks)
    passes, hist = 0, []
    while len(toks) - len(prompt) < n_new:
        m = min(block, n_new - (len(toks) - len(prompt)))
        r = jacobi_block(oracle, toks, m, pool=pool, init=init)
        toks = r["tokens"]
        passes += r["passes"]
        hist.extend(r["history"])
        if pool is not None:
            pool.harvest(toks)
    return {"tokens": toks, "generated": toks[len(prompt):],
            "passes": passes, "history": hist}


# ---------------------------------------------------------------- Lookahead window
def lookahead_generate(oracle, prompt, n_new, window=8,
                       refill="pool", init="pool"):
    """Sliding-window exact decoding.  Every pass locks accepted+1
    tokens (>= 1), so passes <= n_new always.  refill: 'jacobi'
    (trajectory shift only), 'pool' (trajectory n-gram pool first,
    trajectory tail as padding), or 'pool-locked' (continuations
    copied only from prompt+locked text, prompt-lookup style;
    trajectory pool guesses are conditioned on wrong tokens and
    can poison the refill)."""
    prompt = list(prompt)
    locked = list(prompt)
    pool = NGramPool()
    pool.harvest(prompt)
    locked_pool = NGramPool()
    locked_pool.harvest(prompt)
    guess = _initial_guess(prompt, min(window, n_new), pool, init)
    hist, passes = [], 0
    while len(locked) - len(prompt) < n_new:
        remaining = n_new - (len(locked) - len(prompt))
        guess = guess[:min(window, remaining)]
        if not guess:
            guess = _initial_guess(locked, min(window, remaining),
                                   pool, init)
        preds_all = oracle.argmax_all(locked + guess)
        passes += 1
        p = preds_all[len(locked) - 1:len(locked) + len(guess)]
        # p[i] predicts guess slot i; p[len(guess)] is the bonus
        # after the whole guess.  len(p) == len(guess) + 1.
        a = _accepted(guess, p)
        new_locked = guess[:a] + [p[a]]
        lock_n = min(len(new_locked), remaining)
        hist.append({"pass": passes, "guess": list(guess),
                     "preds": list(p), "accepted": a,
                     "locked": lock_n, "rows": len(locked) + len(guess)})
        pool.harvest(locked + guess)
        pool.harvest(locked + p[:-1])
        locked = locked + new_locked[:lock_n]
        pool.harvest(locked)
        locked_pool.harvest(locked)
        if len(locked) - len(prompt) >= n_new:
            break
        # refill the window ahead of the new locked prefix
        need = min(window, n_new - (len(locked) - len(prompt)))
        traj = list(p[a + 1:])          # Jacobi trajectory tail
        if refill in ("pool", "pool-locked"):
            cont = (pool if refill == "pool"
                    else locked_pool).lookup(locked, need)
            guess = (cont + traj + [locked[-1]] * need)[:need] \
                if cont else (traj + [locked[-1]] * need)[:need]
        else:
            guess = (traj + [locked[-1]] * need)[:need]
    return {"tokens": locked, "generated": locked[len(prompt):],
            "passes": passes, "history": hist}


# ---------------------------------------------------------------- Anderson proposer
def _expected_embedding(oracle, logits_row, topk):
    """E[Emb] under softmax(logits / ONE), top-k truncated and
    renormalized.  Returns (expected_row, argmax_token, top1_prob)."""
    lg = logits_row.astype(np.float64) / S.ONE
    if topk and topk < len(lg):
        idx = np.argpartition(-lg, topk)[:topk]
    else:
        idx = np.arange(len(lg))
    z = lg[idx] - lg[idx].max()
    w = np.exp(z)
    w /= w.sum()
    emb = oracle.embed_float([int(i) for i in idx])
    return w @ emb, int(idx[int(np.argmax(w))]), float(w.max())


def anderson_block(oracle, prompt, m, pool=None, init="pool",
                   depth=5, beta=1.0, topk=32, max_iter=None,
                   verify="stable"):
    """Anderson-accelerated soft iteration for one block, closed by
    exact verification + prefix locking.

    verify: 'stable' = verify once the discrete guess stops
    changing (or max_iter hit); the verification pass locks
    accepted+1 tokens, which may be < m -- caller continues with
    the remainder.  Returns locked tokens for this block (1..m),
    total passes (soft + verification), and diagnostics."""
    prompt = list(prompt)
    if max_iter is None:
        max_iter = m
    g0 = _initial_guess(prompt, m, pool, init)
    X = oracle.embed_float(g0).astype(np.float64)
    hist_X, hist_R = [], []
    hist = []
    prev_guess = None
    guess = list(g0)
    soft_passes = 0
    for k in range(1, max_iter + 1):
        logits = oracle.soft_logits(prompt, X)
        soft_passes += 1
        GX = np.empty_like(X)
        guess, top1 = [], []
        for i in range(m):
            GX[i], tok, p1 = _expected_embedding(oracle, logits[i], topk)
            guess.append(tok)
            top1.append(p1)
        R = GX - X
        hist.append({"iter": k, "guess": list(guess),
                     "residual": float(np.linalg.norm(R) /
                                       np.sqrt(m)),
                     "top1_prob_mean": float(np.mean(top1)),
                     "guess_changed": (prev_guess is not None and
                                       guess != prev_guess)})
        if verify == "stable" and prev_guess is not None \
                and guess == prev_guess:
            break
        prev_guess = list(guess)
        if k == max_iter:
            break
        hist_X.append(X.copy())
        hist_R.append(R.copy())
        if len(hist_X) > depth:
            hist_X.pop(0)
            hist_R.pop(0)
        if len(hist_X) == 1:
            X = X + beta * R
            continue
        # Anderson: min ||sum alpha_i R_i|| s.t. sum alpha = 1
        Rm = np.stack([r.ravel() for r in hist_R], axis=1)  # (d, h)
        h = Rm.shape[1]
        gram = Rm.T @ Rm
        ridge = 1e-10 * (np.trace(gram) / h + 1e-30)
        kkt = np.zeros((h + 1, h + 1))
        kkt[:h, :h] = gram + ridge * np.eye(h)
        kkt[:h, h] = 1.0
        kkt[h, :h] = 1.0
        rhs = np.zeros(h + 1)
        rhs[h] = 1.0
        try:
            alpha = np.linalg.solve(kkt, rhs)[:h]
        except np.linalg.LinAlgError:
            alpha = np.zeros(h)
            alpha[-1] = 1.0
        safeguard = None
        if not np.all(np.isfinite(alpha)) or \
                np.abs(alpha).sum() > 10.0:
            alpha = np.zeros(h)
            alpha[-1] = 1.0
            safeguard = "alpha-clip"
        X_next = sum(alpha[i] * (hist_X[i] + beta * hist_R[i])
                     for i in range(h))
        # norm safeguard: soft rows must stay near the embedding
        # manifold scale or the next forward is meaningless
        ref = np.linalg.norm(GX, axis=1).mean() + 1e-9
        if np.linalg.norm(X_next, axis=1).mean() > 3.0 * ref:
            X_next = 0.5 * (X_next + GX)
            safeguard = (safeguard or "") + "+norm-damp"
        hist[-1]["alpha"] = [float(v) for v in alpha]
        if safeguard:
            hist[-1]["safeguard"] = safeguard
        X = X_next
    # exact verification pass: prefix-lock whatever is right
    preds_all = oracle.argmax_all(prompt + guess)
    p = preds_all[len(prompt) - 1:len(prompt) + m]
    a = _accepted(guess, p)
    locked = (guess[:a] + [p[a]])[:m]
    if pool is not None:
        pool.harvest(prompt + guess)
        pool.harvest(prompt + p[:-1])
    return {"tokens": prompt + locked, "generated": locked,
            "passes": soft_passes + 1, "soft_passes": soft_passes,
            "accepted": a, "history": hist,
            "final_guess": list(guess)}


def anderson_generate(oracle, prompt, n_new, block=8, depth=5,
                      beta=1.0, topk=32, max_iter=None, init="pool"):
    toks = list(prompt)
    pool = NGramPool()
    pool.harvest(toks)
    passes, soft, hist = 0, 0, []
    while len(toks) - len(prompt) < n_new:
        m = min(block, n_new - (len(toks) - len(prompt)))
        r = anderson_block(oracle, toks, m, pool=pool, init=init,
                           depth=depth, beta=beta, topk=topk,
                           max_iter=max_iter)
        assert r["generated"], "verification must lock >= 1 token"
        toks = r["tokens"]
        passes += r["passes"]
        soft += r["soft_passes"]
        hist.append({"block_m": m, "locked": len(r["generated"]),
                     "accepted": r["accepted"],
                     "soft_passes": r["soft_passes"],
                     "iters": r["history"]})
        pool.harvest(toks)
    return {"tokens": toks, "generated": toks[len(prompt):],
            "passes": passes, "soft_passes": soft, "history": hist}
