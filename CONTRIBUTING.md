# Contributing to Alkaid

Alkaid follows the Bitcoin Core convention: the protocol rules are fixed and
hard; implementations compete freely.

## Ground rules

- **Spec first.** The integer inference spec, verification rules, and
  settlement rules are the protocol. Changes to them need a written rationale
  in `doc/` and must keep bit-exact verification intact.
- **No floating point inside verification-critical kernels.** Integer
  accumulation only; any parallel order must give bit-identical output.
- **Zero issuance is invariant.** No change may mint redeemable ACU outside
  real paid orders.
- **Tests must pass.** Run `./test.sh` before submitting.

## How to contribute

1. Open an issue describing the change (bug, kernel optimization, hardware
   support, client, docs).
2. Fork, branch, implement, add tests.
3. Open a pull request with benchmark numbers for performance work
   (same hardware, same model, before/after).

Miner implementations in any language/hardware are welcome as separate
projects; they only need to speak the shard protocol and pass hash
verification.
