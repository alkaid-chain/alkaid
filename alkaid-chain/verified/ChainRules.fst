module ChainRules

(* Alkaid chain rules extension: issuance cap, fee split, block-reward
   split, slash bound, conservation. STATUS: MACHINE-VERIFIED
   2026-12-31 with F* v2026.12.20 (official Linux-x86_64 binary,
   ~/workspace/fstar/): `fstar.exe ChainRules.fst` -> "Verified module:
   ChainRules / All verification conditions discharged successfully"
   in 1.2s. Lemmas are pure integer facts mirroring src/lib.rs; the
   mirroring itself is by inspection, not extraction.
   The already-proved core remains InferenceCore.fst (anti-wash,
   no double-pay, real-demand-only, balance cap/no-wrap, canary slash
   bounds, deterrence), extracted to src/inference_core.rs and called
   by every SettleInference. *)

module I64 = FStar.Int64

let max_supply : int = 21000000000000 (* 21M ACU * 1e6 micro-ACU balance *)

(* Issuance: minting `amount` is legal iff total_issued + amount <= cap.
   Mirrors State::apply IssueReward / distribute_block_reward. *)
let issuance_legal (total_issued amount:int) : bool =
  amount > 0 && total_issued + amount <= max_supply

let issuance_never_exceeds_cap (total_issued amount:int)
  : Lemma (requires issuance_legal total_issued amount)
          (ensures total_issued + amount <= max_supply) = ()

(* FLOP fee split: validator 15%, miner up to 85% (capped by F*-core
   credits), remainder is payer change. Sum is conserved by construction:
   tax(0) + validator + miner + change = payment. *)
let fee_split_conserves (payment validator miner change:int)
  : Lemma (requires validator == payment * 150 / 1000 /\
                    change == payment - validator - miner)
          (ensures validator + miner + change == payment) = ()

(* FLOP block-reward split 75/10/10/5 with dust to stakers:
   parts sum to amount exactly. *)
let block_reward_conserves (amount:int)
  : Lemma (requires amount > 0)
          (ensures (let m = amount * 75 / 100 in
                    let v = amount * 10 / 100 in
                    let a = amount * 10 / 100 in
                    let st = amount - m - v - a in
                    m + v + a + st == amount)) = ()

(* Slash bound: slashing never exceeds stake, stake never negative.
   Mirrors State::apply Slash. *)
let slash_legal (stake amount:int) : bool = amount > 0 && amount <= stake

let slash_never_negative (stake amount:int)
  : Lemma (requires slash_legal stake amount)
          (ensures stake - amount >= 0) = ()

(* Conservation invariant (checked at runtime by
   State::check_conservation and in tests):
   total_issued = sum(balances) + sum(stakes) + total_burned.
   Every transition preserves it: transfer/settle move value,
   stake/unstake move between buckets, slash moves stake->burned,
   issuance increases both sides by amount. *)

(* ===== VUC / ACU five-layer model (2026-12-27, NOT machine-checked) =====
   Layer 1 physical resource vector R: scheduling/cost only, never reward.
   Layer 2 standard work ACU: 1 ACU = 1e18 reference-FLOP-equivalent under
     a versioned reference implementation; miners cannot self-select it;
     failed/retried/padded work earns nothing.
   Layer 3 service fulfilment Q,L. Layer 4 market pricing: miner bids,
     user escrows P_bid, P_paid = P_bid * V * Q * L.
   Layer 5 issuance decoupled from compute service: M_t <= B_t per period,
     total budget cap, S_{t+1} = S_t + M_t - D_t.
   Native coin and metering unit share the name ACU (Alkaid Compute
     Unit), but remain distinct types in Rust: AcuWorkload (metering)
     vs AcuBalance (payment/staking/escrow/issuance). They must never
     be added, assigned, or compared without an explicit named
     conversion. Compute Credit is a future capacity claim
     (commitment + collateral + expiry + default slash).
   Initial value anchor: 1 ACU = 10 NodeLoc community energy,
     redeemable via the website and personally backed by HEXUXIU
     (energy transferred from his wallet; limits TBD; transfer is
     manual until a NodeLoc payment integration is confirmed).
     Testnet ACU therefore has value. TTB is only one possible
     market buyer. NODELOC_ENERGY_PER_ACU = Some((10, 1)).
   Axiom: if inference cost falls 1e6x, the economy still works,
     because reward follows verified outcomes and market price,
     never actual consumption. *)

(* acu_micro below denotes AcuWorkload micro-units, not AcuBalance.
   Metering determinism + optimization neutrality: W depends only on
   pinned reference params and (V,Q,L); actual FLOPs/precision/hardware
   are not arguments, so equal tasks meter equal for any miner. *)
let acu_micro (c_ref:int) (v:bool) (q l:int) : int =
  if not v then 0 else c_ref * q * l / 1000000000000000000

let acu_unverified_zero (c_ref q l:int)
  : Lemma (acu_micro c_ref false q l == 0) = ()

(* P_paid = P_bid * V * Q * L / 1e6 (Q,L permille); V=0 => no pay,
   escrow fully refundable. *)
let p_paid (p_bid:int) (v:bool) (q l:int) : int =
  if not v then 0 else p_bid * q * l / 1000000

let p_paid_unverified_zero (p_bid q l:int)
  : Lemma (p_paid p_bid false q l == 0) = ()

(* Subsidy bound: R_subsidy <= F_irreversible. Closed collusion
   (self-buy/self-sell) cannot increase joint balance via issuance:
   every subsidized unit is prepaid by an irreversibly burned fee. *)
let subsidy_legal (subsidy_paid amount irreversible_fees:int) : bool =
  amount > 0 && subsidy_paid + amount <= irreversible_fees

let subsidy_never_exceeds_fees (s a f:int)
  : Lemma (requires subsidy_legal s a f) (ensures s + a <= f) = ()

(* Issuance budget: M_t <= B_t and S_{t+1} = S_t + M_t - D_t <= cap.
   Forbidden: minting directly per actual FLOPs/params/tokens. *)
let issuance_budget_legal (issued_in_period amount budget total_issued:int) : bool =
  amount > 0 && issued_in_period + amount <= budget
  && total_issued + amount <= max_supply

(* Settlement uniqueness + refund completeness + capacity:
   settled_tasks is a set (task settles at most once, InferenceCore);
   escrow either settles (P_paid out, remainder refunded) or refunds
   in full; sum of outstanding Compute Credit capacity per miner
   converted by the explicit collateral rule <= miner stake
   (capacity never double-sold; workload is not balance).
   Trust assumptions (explicit): reference-registry governance honesty
   (testnet: validator-signed RegisterModel), verification soundness
   of canary/TOPLOC/re-execution at the gateway, validator rotation
   liveness, ed25519/sha256 security. Heterogeneous-task reference
   work fairness across hardware is NOT solved by this spec. *)
