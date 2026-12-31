"""Bridge to the F*-extracted Rust adjudication core (verified/inference_core.rs).

Choice: ctypes over a cdylib built from the extraction product.
Why: the gateway is Python stdlib; ctypes calls the *actual proved code*
in-process (no subprocess per settlement, no re-implementation drift).
A subprocess would add latency/failure modes per task; rewriting the logic
in Python would silently fork the proved semantics.

If the .so is missing we try to rebuild it with rustc (PATH or ~/.cargo/bin).
Only if that fails do we fall back to an exact Python port of the same
functions, and BACKEND says which path is live so tests/operators can tell.
"""
import ctypes, os, shutil, subprocess

APPLIED, DUPLICATE, REJECTED = 0, 1, 2
_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "_inference_core.so")
_SRC = os.path.join(_HERE, "..", "verified", "inference_core.rs")

def _load():
    if not os.path.exists(_SO):
        rustc = shutil.which("rustc") or os.path.expanduser("~/.cargo/bin/rustc")
        if os.path.exists(rustc):
            subprocess.run([rustc, "--edition", "2021", "--crate-type", "cdylib",
                            "-O", _SRC, "-o", _SO], check=False,
                           capture_output=True, timeout=300)
    if not os.path.exists(_SO):
        return None
    lib = ctypes.CDLL(_SO)
    i64, b = ctypes.c_int64, ctypes.c_bool
    lib.cin_adjudicate_assign.argtypes = [b, b, i64]
    lib.cin_adjudicate_assign.restype = ctypes.c_int
    lib.cin_adjudicate_reward.argtypes = [b, b, i64, i64, i64, i64, ctypes.POINTER(i64)]
    lib.cin_adjudicate_reward.restype = ctypes.c_int
    lib.cin_adjudicate_canary.argtypes = [b, i64, i64, i64, ctypes.POINTER(i64), ctypes.POINTER(i64)]
    lib.cin_adjudicate_canary.restype = ctypes.c_int
    return lib

_lib = _load()
BACKEND = "rust-ctypes" if _lib else "python-port"

def adjudicate_assign(same_owner: bool, model_match: bool, rep_permille: int) -> int:
    if _lib:
        return _lib.cin_adjudicate_assign(same_owner, model_match, rep_permille)
    if same_owner or not model_match or rep_permille < 300:
        return REJECTED
    return APPLIED

def adjudicate_reward(already_paid, real_demand, balance, out_tokens,
                      quality_permille, rate):
    """Returns (verdict, new_balance), all integer micro-credits."""
    if _lib:
        out = ctypes.c_int64(balance)
        v = _lib.cin_adjudicate_reward(already_paid, real_demand, balance,
                                       out_tokens, quality_permille, rate,
                                       ctypes.byref(out))
        return v, out.value
    cap = 4611686018427387904
    if already_paid:
        return DUPLICATE, balance
    if (not real_demand or out_tokens <= 0 or out_tokens > 10_000_000
            or quality_permille <= 0 or quality_permille > 10_000
            or rate <= 0 or rate > 1_000_000 or balance < 0 or balance > cap):
        return REJECTED, balance
    credits = out_tokens * quality_permille * rate // 1_000_000
    if credits > cap - balance:
        return REJECTED, balance
    return APPLIED, balance + credits

def adjudicate_canary(passed, rep_permille, balance, slash_amt):
    """Returns (verdict, new_rep_permille, new_balance)."""
    if _lib:
        rep, bal = ctypes.c_int64(rep_permille), ctypes.c_int64(balance)
        v = _lib.cin_adjudicate_canary(passed, rep_permille, balance, slash_amt,
                                       ctypes.byref(rep), ctypes.byref(bal))
        return v, rep.value, bal.value
    if balance < 0:
        return REJECTED, rep_permille, balance
    if passed:
        return APPLIED, (1000 if rep_permille > 990 else rep_permille + 10), balance
    take = balance if slash_amt > balance else (0 if slash_amt < 0 else slash_amt)
    return APPLIED, rep_permille // 2, balance - take
