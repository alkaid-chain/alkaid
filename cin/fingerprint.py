"""TOPLOC-style fingerprint: protocol + adjudication layer (prototype).

Miner commits a hash chain over output segments (default 32 tokens):
  h_i = SHA256(h_{i-1} || model_id || seed || segment_tokens)
Genesis h_-1 binds task_id + prompt hash, so a fingerprint cannot be
replayed onto another task. Gateway stores the commitment at complete
time; audit later asks any miner (or itself, given the text) to recompute
a challenged segment and compare.

Honest scope (see TOPLOC.md): this proves output consistency /
non-repudiation of the submitted token sequence. It does NOT prove the
real model produced it -- a cheater can hash any text. Real-model proof
needs engine-exposed activations (true TOPLOC) or logprobs fingerprints.
Stdlib only."""
import hashlib, json

SEG = 32  # tokens per segment, mirrors TOPLOC's 32-token activation block

def _h(*parts):
    m = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else str(p).encode()
        m.update(len(b).to_bytes(4, "big")); m.update(b)  # length-prefix: no ambiguity
    return m.hexdigest()

def segment_tokens(tokens, seg=SEG):
    return [tokens[i:i + seg] for i in range(0, len(tokens), seg)] or [[]]

def fingerprint(tokens, model_id, seed=0, task_id="", prompt="", seg=SEG):
    """tokens: list[int] token ids (or list[str] pieces). Returns commitment dict."""
    prev = _h("cin-fp-v1", task_id, _h(prompt), model_id, seed)
    chain = []
    for s in segment_tokens(list(tokens), seg):
        prev = _h(prev, model_id, seed, json.dumps(s, ensure_ascii=False))
        chain.append(prev)
    return {"v": 1, "kind": "tokens", "seg": seg, "model": model_id,
            "seed": seed, "n_tokens": len(tokens), "chain": chain,
            "root": chain[-1]}

def fingerprint_text(text, model_id, seed=0, task_id="", prompt="", seg=SEG):
    """Fallback when engine gives no token ids: segment by characters.
    Weaker (tokenizer-dependent boundaries) but same commitment shape."""
    return fingerprint(list(text), model_id, seed, task_id, prompt, seg)

def _recompute(fp, tokens, task_id, prompt, logprobs=None):
    """Rebuild commitment of fp's kind. For logprobs kind, tokens are the
    token pieces (or list(result text) chars from core.audit_fingerprint --
    then pieces are re-derived by joining; see below) and logprobs default
    to the committed qlps dequantized, which checks text<->qlps binding.
    A verifier with teacher-forced logprobs passes them explicitly and
    should ALSO call logprobs_match for tolerance."""
    if fp.get("kind") == "logprobs":
        pieces = list(tokens)
        # core audit passes list(result_text): chars, not pieces. Pieces
        # join to the text, so if char count != n_tokens, we cannot split
        # reliably -- fall back to checking qlps length + chain over the
        # joined text segmented by qlps count is impossible; signal via
        # pieces=None and let caller pass real pieces.
        if len(pieces) != fp["n_tokens"]:
            # Reconstruct pieces only if stored; else mismatch.
            pieces = fp.get("pieces")
            if pieces is None or "".join(pieces) != "".join(tokens):
                return None
        lps = logprobs if logprobs is not None else \
            [q / QSCALE for q in fp.get("qlps", [])]
        if len(lps) != len(pieces):
            return None
        return fingerprint_logprobs(pieces, lps, fp["model"], fp["seed"],
                                    task_id, prompt, fp["seg"])
    return fingerprint(tokens, fp["model"], fp["seed"], task_id, prompt,
                       fp["seg"])

def verify(fp, tokens, task_id="", prompt="", logprobs=None):
    """Full recompute. True iff commitment matches exactly (quantized)."""
    try:
        re = _recompute(fp, tokens, task_id, prompt, logprobs)
    except Exception:
        return False
    return bool(re) and re["chain"] == fp["chain"] \
        and re["n_tokens"] == fp["n_tokens"]

def challenge_segment(fp, tokens, idx, task_id="", prompt="", logprobs=None):
    """Audit one segment: recompute chain up to idx, compare that link.
    Returns True/False; out-of-range idx is a failed audit (False)."""
    if idx < 0 or idx >= len(fp.get("chain", [])): return False
    try:
        re = _recompute(fp, tokens, task_id, prompt, logprobs)
    except Exception:
        return False
    return bool(re) and idx < len(re["chain"]) \
        and re["chain"][idx] == fp["chain"][idx]

def audit_verdict(fp, tokens, idx, task_id="", prompt="", logprobs=None):
    """Map fingerprint audit to canary outcome for F* adjudicate_canary.
    logprobs-kind mismatch is the same canary failure as token kind.
    Returns dict; caller passes ok=... into vc.adjudicate_canary."""
    ok = challenge_segment(fp, tokens, idx, task_id, prompt, logprobs)
    kind = fp.get("kind", "tokens")
    return {"ok": ok, "segment": idx, "kind": kind,
            "reason": f"{kind}-fingerprint-match" if ok
                      else f"{kind}-fingerprint-mismatch"}

# --- logprobs middle tier -------------------------------------------------
# Quantize to centi-nats: round(lp*100). Cross-hardware float noise in
# logprobs is typically <1e-3..1e-2 nats for same weights/engine; 0.01
# granularity absorbs most jitter while a different (smaller/quantized)
# model diverges by >>0.01 on many tokens. See TOPLOC.md tolerance notes.
QSCALE = 100

def quantize_logprob(lp):
    return int(round(float(lp) * QSCALE))

def fingerprint_logprobs(pieces, logprobs, model_id, seed=0, task_id="",
                         prompt="", seg=SEG):
    """pieces: list[str] token pieces; logprobs: list[float] same length.
    Segment hash binds pieces + quantized logprobs. Quantized values are
    stored in the commitment as the audit anchor: a verifier teacher-forces
    the segment and compares its logprobs against qlps within tolerance
    (logprobs_match), while the chain binds qlps to the submitted text so
    neither can be altered after the fact."""
    pieces, logprobs = list(pieces), list(logprobs)
    if len(pieces) != len(logprobs):
        raise ValueError("pieces/logprobs length mismatch")
    qlps = [quantize_logprob(x) for x in logprobs]
    prev = _h("cin-fp-v2-logprobs", task_id, _h(prompt), model_id, seed)
    chain = []
    for i in range(0, max(len(pieces), 1), seg):
        prev = _h(prev, model_id, seed,
                  json.dumps(pieces[i:i + seg], ensure_ascii=False),
                  json.dumps(qlps[i:i + seg]))
        chain.append(prev)
    return {"v": 2, "kind": "logprobs", "seg": seg, "model": model_id,
            "seed": seed, "n_tokens": len(pieces), "qlps": qlps,
            "pieces": pieces, "chain": chain, "root": chain[-1]}

def extract_logprobs(choice):
    """OpenAI-compat choice -> (pieces, logprobs) or (None, None) if the
    engine did not return logprobs (caller downgrades to token chain)."""
    try:
        content = choice["logprobs"]["content"]
        pieces = [c["token"] for c in content]
        lps = [float(c["logprob"]) for c in content]
        if not pieces or len(pieces) != len(lps):
            return None, None
        return pieces, lps
    except Exception:
        return None, None

def logprobs_match(fp, recomputed_logprobs, tol_centi=1, min_frac=0.95):
    """Verifier-side tolerance check: fraction of tokens whose recomputed
    quantized logprob is within tol_centi (default ±0.01 nats) of the
    committed qlps must reach min_frac. Exact hash equality would false-
    positive on float jitter; a wrong model fails on far more tokens."""
    qlps = fp.get("qlps") or []
    rec = [quantize_logprob(x) for x in recomputed_logprobs]
    if not qlps or len(rec) != len(qlps):
        return False
    ok = sum(1 for a, b in zip(qlps, rec) if abs(a - b) <= tol_centi)
    return ok / len(qlps) >= min_frac
