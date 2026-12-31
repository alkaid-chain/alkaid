module ShardGateway

(* ================================================================
   Shard pipeline gateway -- formal model of cin/shard_gateway.py
   (ShardBook: submit / complete / _audit / _audit_result /
    _handle_cheat / _advance / _settle), plus the escrow/bond money
   movements it drives through cin/chain.py (escrow/settle,
   LockBond/SlashBond).

   One job: n_steps generation steps, each step flows through
   n_blocks layer-blocks in pipeline order; block b of every step is
   assigned to one miner (reassignable after a cheat).  Each block
   execution is submitted with its output bytes and a claimed hash
   chained to the previous block of the same step:

       H_i = sha256( H_{i-1} | block_idx | sha256(input) | output )

   (cin/shard.py block_hash; H_{-1} is the genesis/empty prev_hash,
   reset every step).  After submission the gateway either lets the
   block advance unaudited (random audit not selected) or audits it
   by recompute-and-compare-hash (reference weights inline, or a
   redundant miner).  Audit mismatch = cheat: the miner's bond is
   slashed to the buyer, the record is dropped, the block is
   reassigned and redispatched with the same input.  When all steps
   finish, the job's escrow is split over accepted block executions
   proportionally to layers (weight), i.e. layers x steps in total;
   division dust is refunded to the buyer.  A failed job refunds the
   whole remaining escrow.

   Money is nat micro-units.  Two conserved pots:
     escrow pot:  paid (to miners) + refunded (to buyer) + remaining
                  == escrow
     bond pot:    slashed (to buyer) + sum of locked bonds
                  == initial locked bonds
   Nothing is burned; the only destinations are miners and buyer.

   AXIOMS -- exactly two, both about the hash, both marked AXIOM:
     A0  sha256 is an opaque function bytes -> hash.
     A1  sha256 is collision resistant (injective).  This is the
         idealised form of "hash equal => output equal"; real
         SHA-256 gives this only computationally.  Everything else
         in this file is proved, no admit / assume.
   ================================================================ *)

module L = FStar.List.Tot
module M = FStar.Math.Lemmas

(* ---------- hash abstraction ---------- *)

type bytes = list nat
type hash = nat

(* AXIOM A0: sha256 is opaque. *)
assume val sha256 : bytes -> Tot hash

(* AXIOM A1: collision resistance, idealised as injectivity.
   Hash equality therefore implies byte equality. *)
assume val sha256_collision_resistant :
  x:bytes -> y:bytes ->
  Lemma (requires sha256 x == sha256 y) (ensures x == y)

(* Python: prev_hash = "" at step start, block_hash feeds 32 zero
   bytes.  Modelled as the genesis hash 0. *)
let genesis : hash = 0

(* H_i = sha256(H_{i-1} | block | sha256(in) | out).
   The list encoding fixes the positions of prev/block/input-hash,
   so equality of chain hashes with equal prev/block/input forces
   equality of outputs (lemma_chain_hash_inj_out, via A1). *)
let chain_hash (prev:hash) (blk:nat) (inp:bytes) (out:bytes) : hash =
  sha256 (prev :: blk :: sha256 inp :: out)

let lemma_chain_hash_inj_out (prev:hash) (blk:nat) (inp:bytes)
                             (o1 o2:bytes)
  : Lemma (requires chain_hash prev blk inp o1 ==
                    chain_hash prev blk inp o2)
          (ensures o1 == o2) =
  sha256_collision_resistant (prev :: blk :: sha256 inp :: o1)
                             (prev :: blk :: sha256 inp :: o2)

let lemma_chain_hash_neq_out (prev:hash) (blk:nat) (inp:bytes)
                             (o1 o2:bytes)
  : Lemma (requires o1 <> o2)
          (ensures chain_hash prev blk inp o1 <>
                   chain_hash prev blk inp o2) =
  if chain_hash prev blk inp o1 == chain_hash prev blk inp o2
  then lemma_chain_hash_inj_out prev blk inp o1 o2

(* ---------- state ---------- *)

type miner = nat

type phase =
  | Running    (* pipeline in flight *)
  | Done       (* all steps accepted, awaiting settlement *)
  | Failed     (* cheat with no replacement / aborted *)
  | Settled    (* every accepted block settled, dust refunded *)
  | Refunded   (* failed job, remaining escrow refunded *)

type outcome =
  | PendingAudit   (* submission stored, audit decision next *)
  | Accepted       (* block accepted, pipeline advanced *)
  | AuditOk        (* audited, hashes match, block accepted *)
  | CheatDetected  (* audited, hashes differ, bond slashed *)
  | PaidOut        (* one block execution settled *)
  | Reassigned     (* block given to a replacement miner *)
  | Closed         (* job failed / refunded / settlement finished *)
  | Rejected       (* illegal submission, state unchanged *)
  | NoOp           (* illegal transition, state unchanged *)

(* One accepted block execution: (step, block) is its identity,
   weight = layers in the block (settlement share numerator). *)
noeq type record_ = {
  r_step   : nat;
  r_blk    : nat;
  r_miner  : miner;
  r_weight : nat;
  r_hash   : hash;
}

(* A submitted-but-not-yet-decided block execution.  The gateway
   holds the input/output bytes until the audit verdict, exactly
   like job.pending_audit / job.pending_out in Python. *)
noeq type pending = {
  p_miner : miner;
  p_prev  : hash;
  p_inp   : bytes;
  p_out   : bytes;
  p_hash  : hash;
}

noeq type state = {
  (* escrow pot *)
  escrow    : nat;   (* deposited for this job, fixed at create *)
  remaining : nat;   (* still in escrow *)
  paid      : nat;   (* settled to miners *)
  refunded  : nat;   (* returned to buyer (incl. division dust) *)
  (* bond pot *)
  slash_amt : nat;   (* agreed slash per detected cheat *)
  slashed   : nat;   (* taken from bonds, paid to buyer *)
  bonds     : list (miner & nat);  (* currently locked, per miner *)
  bonds0    : nat;   (* initially locked total, fixed at create *)
  (* job shape *)
  n_blocks  : pos;
  n_steps   : nat;
  layers    : list nat;    (* layers per block, length n_blocks *)
  assigned  : list miner;  (* miner per block, length n_blocks *)
  (* pipeline cursor *)
  step       : nat;
  blk        : nat;        (* < n_blocks *)
  chain_head : hash;       (* H of last accepted block this step *)
  phase      : phase;
  pend       : option pending;
  accepted   : list record_;
  settled_keys : list (nat & nat);
  cheats     : list miner;
}

(* ---------- small helpers ---------- *)

let rec nth_or (l:list nat) (i:nat) (d:nat) : Tot nat =
  match l with
  | [] -> d
  | x :: tl -> if i = 0 then x else nth_or tl (i - 1) d

let rec nth_miner (l:list miner) (i:nat) (d:miner) : Tot miner =
  match l with
  | [] -> d
  | x :: tl -> if i = 0 then x else nth_miner tl (i - 1) d

let rec set_nth_miner (l:list miner) (i:nat) (v:miner)
  : Tot (list miner) =
  match l with
  | [] -> []
  | x :: tl -> if i = 0 then v :: tl else x :: set_nth_miner tl (i - 1) v

let rec lemma_set_nth_length (l:list miner) (i:nat) (v:miner)
  : Lemma (L.length (set_nth_miner l i v) == L.length l) =
  match l with
  | [] -> ()
  | _ :: tl -> if i = 0 then () else lemma_set_nth_length tl (i - 1) v

let rec lemma_nth_set_same (l:list miner) (i:nat) (v:miner) (d:miner)
  : Lemma (requires i < L.length l)
          (ensures nth_miner (set_nth_miner l i v) i d == v) =
  match l with
  | [] -> ()
  | _ :: tl -> if i = 0 then () else lemma_nth_set_same tl (i - 1) v d

(* bonds: association list, first match wins *)
let rec bond_of (bonds:list (miner & nat)) (m:miner) : Tot nat =
  match bonds with
  | [] -> 0
  | (m', amt) :: tl -> if m' = m then amt else bond_of tl m

let rec set_bond (bonds:list (miner & nat)) (m:miner) (v:nat)
  : Tot (list (miner & nat)) =
  match bonds with
  | [] -> [(m, v)]
  | (m', amt) :: tl ->
      if m' = m then (m, v) :: tl else (m', amt) :: set_bond tl m v

let rec sum_bonds (bonds:list (miner & nat)) : Tot nat =
  match bonds with
  | [] -> 0
  | (_, amt) :: tl -> amt + sum_bonds tl

let rec lemma_bond_of_set_same (bonds:list (miner & nat))
                               (m:miner) (v:nat)
  : Lemma (bond_of (set_bond bonds m v) m == v) =
  match bonds with
  | [] -> ()
  | (m', _) :: tl ->
      if m' = m then () else lemma_bond_of_set_same tl m v

let rec lemma_bond_of_set_other (bonds:list (miner & nat))
                                (m m2:miner) (v:nat)
  : Lemma (requires m2 <> m)
          (ensures bond_of (set_bond bonds m v) m2 ==
                   bond_of bonds m2) =
  match bonds with
  | [] -> ()
  | (m', _) :: tl ->
      if m' = m then ()
      else if m' = m2 then ()
      else lemma_bond_of_set_other tl m m2 v

(* Updating one bond moves the total by exactly the delta:
   sum' + old == sum + new.  Holds whether or not m was present
   (absent means old == 0 and the entry is created). *)
let rec lemma_sum_bonds_set (bonds:list (miner & nat))
                            (m:miner) (v:nat)
  : Lemma (sum_bonds (set_bond bonds m v) + bond_of bonds m ==
           sum_bonds bonds + v) =
  match bonds with
  | [] -> ()
  | (m', amt) :: tl ->
      if m' = m then ()
      else lemma_sum_bonds_set tl m v

(* ---------- proportional split arithmetic ----------
   share_i = escrow * w_i / W  (floor), W = sum of weights.
   Python _settle splits the job quote by layer share the same way
   (per owner aggregated; here per accepted block execution, owner
   total = sum of its executions). *)

let rec sum_nat (ws:list nat) : Tot nat =
  match ws with
  | [] -> 0
  | w :: tl -> w + sum_nat tl

let rec sum_shares (e:nat) (w_total:pos) (ws:list nat) : Tot nat =
  match ws with
  | [] -> 0
  | w :: tl -> e * w / w_total + sum_shares e w_total tl

(* w_total * sum(shares) <= e * sum(weights): each floor share
   loses less than one w_total-th of its exact value. *)
let rec lemma_sum_shares_bound (e:nat) (w_total:pos) (ws:list nat)
  : Lemma (w_total * sum_shares e w_total ws <= e * sum_nat ws) =
  match ws with
  | [] -> ()
  | w :: tl ->
      lemma_sum_shares_bound e w_total tl;
      M.lemma_div_mod (e * w) w_total;
      (* e*w = w_total * ((e*w)/w_total) + (e*w) % w_total,
         remainder >= 0, so w_total * share <= e * w *)
      assert (w_total * (e * w / w_total) <= e * w);
      M.lemma_mult_le_left w_total (sum_shares e w_total tl)
                           (sum_shares e w_total tl);
      assert (w_total * (e * w / w_total + sum_shares e w_total tl) ==
              w_total * (e * w / w_total) +
              w_total * sum_shares e w_total tl)
        by (FStar.Tactics.Canon.canon ())

(* Hence splitting the whole escrow by weight never overpays:
   sum of floor shares <= escrow.  The shortfall is division dust. *)
let lemma_sum_shares_le (e:nat) (ws:list nat)
  : Lemma (requires sum_nat ws > 0)
          (ensures sum_shares e (sum_nat ws) ws <= e) =
  let w_total = sum_nat ws in
  lemma_sum_shares_bound e w_total ws;
  if sum_shares e w_total ws > e then begin
    M.lemma_mult_lt_left w_total e (sum_shares e w_total ws);
    assert (w_total * e == e * w_total)
      by (FStar.Tactics.Canon.canon ())
  end

(* ---------- invariant ---------- *)

let key_of (r:record_) : nat & nat = (r.r_step, r.r_blk)

let accepted_keys (s:state) : list (nat & nat) =
  L.map key_of s.accepted

let cursor_val (s:state) : nat = s.step * s.n_blocks + s.blk

(* Well-formedness: both money pots conserved, cursor sane, every
   accepted (step,block) distinct and behind the cursor, settled
   keys distinct and drawn from accepted keys, a pending submission
   is always chain-consistent (it was checked at submit time). *)
let wf (s:state) : prop =
  s.paid + s.refunded + s.remaining == s.escrow /\
  s.slashed + sum_bonds s.bonds == s.bonds0 /\
  s.blk < s.n_blocks /\
  L.length s.layers == s.n_blocks /\
  L.length s.assigned == s.n_blocks /\
  L.noRepeats (accepted_keys s) /\
  L.noRepeats s.settled_keys /\
  (forall k. L.mem k s.settled_keys ==>
             L.mem k (accepted_keys s)) /\
  (forall r. L.memP r s.accepted ==>
             r.r_step * s.n_blocks + r.r_blk < cursor_val s /\
             r.r_blk < s.n_blocks) /\
  (Some? s.pend ==> s.phase == Running) /\
  (forall p. s.pend == Some p ==>
             p.p_prev == s.chain_head /\
             p.p_hash == chain_hash p.p_prev s.blk p.p_inp p.p_out /\
             p.p_miner == nth_miner s.assigned s.blk 0) /\
  (s.phase == Settled ==> s.remaining == 0) /\
  (s.phase == Refunded ==> s.remaining == 0)

(* ---------- lookup in accepted records ---------- *)

let rec find_rec (l:list record_) (k:nat & nat)
  : Tot (option record_) =
  match l with
  | [] -> None
  | r :: tl -> if key_of r = k then Some r else find_rec tl k

let rec lemma_find_rec_some (l:list record_) (k:nat & nat)
                            (r:record_)
  : Lemma (requires find_rec l k == Some r)
          (ensures L.memP r l /\ key_of r == k) =
  match l with
  | [] -> ()
  | r0 :: tl ->
      if key_of r0 = k then ()
      else lemma_find_rec_some tl k r

let rec lemma_mem_keys_find_rec (l:list record_) (k:nat & nat)
  : Lemma (requires L.mem k (L.map key_of l))
          (ensures Some? (find_rec l k)) =
  match l with
  | [] -> ()
  | r :: tl ->
      if key_of r = k then ()
      else lemma_mem_keys_find_rec tl k

let rec lemma_mem_keys_exists (l:list record_) (k:nat & nat)
  : Lemma (requires L.mem k (L.map key_of l))
          (ensures exists r. L.memP r l /\ key_of r == k) =
  match l with
  | [] -> ()
  | r :: tl ->
      if key_of r = k then ()
      else lemma_mem_keys_exists tl k

(* ---------- transitions ---------- *)

(* Job creation: buyer escrows `escrow`, miners have `bonds` locked
   (LockBond), blocks tile the layers, each block assigned a miner.
   Python submit() validates the tiling and picks miners; the
   escrow deposit itself is the chain escrow tx (cin/chain.py). *)
let create (escrow slash_amt:nat) (bonds:list (miner & nat))
           (layers:list nat{Cons? layers}) (assigned:list miner)
           (n_steps:nat) : state =
  { escrow = escrow; remaining = escrow; paid = 0; refunded = 0;
    slash_amt = slash_amt; slashed = 0;
    bonds = bonds; bonds0 = sum_bonds bonds;
    n_blocks = L.length layers; n_steps = n_steps;
    layers = layers; assigned = assigned;
    step = 0; blk = 0; chain_head = genesis;
    phase = (if n_steps = 0 then Done else Running);
    pend = None; accepted = []; settled_keys = []; cheats = [] }

let lemma_create_wf (escrow slash_amt:nat) (bonds:list (miner & nat))
                    (layers:list nat{Cons? layers})
                    (assigned:list miner) (n_steps:nat)
  : Lemma (requires L.length assigned == L.length layers)
          (ensures wf (create escrow slash_amt bonds layers
                              assigned n_steps)) = ()

(* Miner submits the current block's output.  Rejected (state
   unchanged) unless: job running, no submission already pending,
   submitter is the assigned miner, claimed prev-hash equals the
   chain head, and claimed hash equals the recomputed chain hash.
   Python complete() checks job/step/block freshness and computes
   the hash itself from the output bytes; the claimed-hash check
   here also covers the head block's logits_hash and the redundant
   auditor's reported hash. *)
let submit (s:state) (m:miner) (inp out:bytes)
           (claimed_prev:hash) (claimed_hash:hash)
  : state & outcome =
  if s.phase <> Running then (s, Rejected)
  else if Some? s.pend then (s, Rejected)
  else if m <> nth_miner s.assigned s.blk 0 then (s, Rejected)
  else if claimed_prev <> s.chain_head then (s, Rejected)
  else if claimed_hash <> chain_hash s.chain_head s.blk inp out
  then (s, Rejected)
  else ({ s with pend = Some { p_miner = m; p_prev = s.chain_head;
                               p_inp = inp; p_out = out;
                               p_hash = claimed_hash } },
        PendingAudit)

let lemma_submit_wf (s:state) (m:miner) (inp out:bytes)
                    (cp ch:hash)
  : Lemma (requires wf s)
          (ensures wf (fst (submit s m inp out cp ch))) = ()

(* Accept the pending block: record it, advance the pipeline cursor
   (wrapping to the next step, resetting the hash chain, after the
   last block), finish the job after the last step.
   Python _advance(). *)
let accept_pending (s:state) : state =
  match s.pend with
  | None -> s
  | Some p ->
      let rec_ = { r_step = s.step; r_blk = s.blk;
                   r_miner = p.p_miner;
                   r_weight = nth_or s.layers s.blk 0;
                   r_hash = p.p_hash } in
      let last = s.blk + 1 = s.n_blocks in
      let step' = if last then s.step + 1 else s.step in
      let blk' = if last then 0 else s.blk + 1 in
      { s with accepted = rec_ :: s.accepted; pend = None;
               step = step'; blk = blk';
               chain_head = (if last then genesis else p.p_hash);
               phase = (if step' >= s.n_steps then Done
                        else Running) }

let lemma_accept_pending_wf (s:state)
  : Lemma (requires wf s /\ Some? s.pend)
          (ensures wf (accept_pending s)) =
  match s.pend with
  | None -> ()
  | Some p ->
      (* cursor advances by exactly one *)
      if s.blk + 1 = s.n_blocks then
        assert (cursor_val (accept_pending s) == cursor_val s + 1)
          by (FStar.Tactics.Canon.canon ())
      else
        assert (cursor_val (accept_pending s) == cursor_val s + 1);
      (* the new key was not accepted before: all accepted keys
         sit strictly behind the cursor, the new key is at it *)
      if L.mem (s.step, s.blk) (accepted_keys s) then begin
        lemma_mem_keys_exists s.accepted (s.step, s.blk);
        assert False
      end;
      L.noRepeats_cons (s.step, s.blk) (accepted_keys s)

(* Random audit not selected: block advances unaudited.
   Python complete() with do_audit = False.  Which blocks get
   audited is the caller's (random) choice; see README. *)
let skip_audit (s:state) : state & outcome =
  match s.pend with
  | None -> (s, NoOp)
  | Some _ -> (accept_pending s, Accepted)

let lemma_skip_audit_wf (s:state)
  : Lemma (requires wf s) (ensures wf (fst (skip_audit s))) =
  match s.pend with
  | None -> ()
  | Some _ -> lemma_accept_pending_wf s

(* Audit by recompute: the auditor (reference weights or a second
   miner) recomputes the block; the gateway compares the chain hash
   of the recomputed output against the submitted hash.
   Match: block accepted, bonds untouched.
   Mismatch: cheat -- slash min(agreed slash, locked bond) from the
   miner to the buyer, drop the submission, cursor does not move
   (the block will be reassigned and redispatched, same input).
   Python _audit() / _audit_result() / _handle_cheat(); there the
   slash takes the whole declared bond contract amount, i.e.
   slash_amt == locked bond in the deployed configuration. *)
let audit (s:state) (recomputed_out:bytes) : state & outcome =
  match s.pend with
  | None -> (s, NoOp)
  | Some p ->
      let h' = chain_hash p.p_prev s.blk p.p_inp recomputed_out in
      if h' = p.p_hash then (accept_pending s, AuditOk)
      else
        let locked = bond_of s.bonds p.p_miner in
        let slash = if s.slash_amt <= locked then s.slash_amt
                    else locked in
        ({ s with pend = None;
                  cheats = p.p_miner :: s.cheats;
                  bonds = set_bond s.bonds p.p_miner
                                   (locked - slash);
                  slashed = s.slashed + slash },
         CheatDetected)

let lemma_audit_wf (s:state) (recomputed_out:bytes)
  : Lemma (requires wf s)
          (ensures wf (fst (audit s recomputed_out))) =
  match s.pend with
  | None -> ()
  | Some p ->
      let h' = chain_hash p.p_prev s.blk p.p_inp recomputed_out in
      if h' = p.p_hash then lemma_accept_pending_wf s
      else begin
        let locked = bond_of s.bonds p.p_miner in
        let slash = if s.slash_amt <= locked then s.slash_amt
                    else locked in
        lemma_sum_bonds_set s.bonds p.p_miner (locked - slash)
      end

(* Reassign the current block to a replacement miner (after a
   cheat, Python _pick(exclude=cheater) + _dispatch).  The caller
   supplies the replacement; that it differs from the cheater and
   covers the layer range is a caller obligation (see README). *)
let reassign (s:state) (alt:miner) : state & outcome =
  if s.phase <> Running then (s, NoOp)
  else if Some? s.pend then (s, NoOp)
  else ({ s with assigned = set_nth_miner s.assigned s.blk alt },
        Reassigned)

let lemma_reassign_wf (s:state) (alt:miner)
  : Lemma (requires wf s) (ensures wf (fst (reassign s alt))) =
  lemma_set_nth_length s.assigned s.blk alt

(* Job failure: cheat with no replacement miner, or abort.
   Python _handle_cheat() no-alt branch sets status = "failed". *)
let fail (s:state) : state & outcome =
  if s.phase <> Running then (s, NoOp)
  else ({ s with phase = Failed; pend = None }, Closed)

let lemma_fail_wf (s:state)
  : Lemma (requires wf s) (ensures wf (fst (fail s))) = ()

(* Refund a failed job: whole remaining escrow back to the buyer.
   On chain this is the escrow refund after its deadline
   (cin/chain.py); the deadline itself is not modelled. *)
let refund (s:state) : state & outcome =
  if s.phase <> Failed then (s, NoOp)
  else ({ s with refunded = s.refunded + s.remaining;
                 remaining = 0; phase = Refunded }, Closed)

let lemma_refund_wf (s:state)
  : Lemma (requires wf s) (ensures wf (fst (refund s))) = ()

(* Settlement of one accepted block execution: proportional share
   escrow * weight / total_weight (layers x steps in aggregate),
   capped by what remains in escrow.  Only in Done phase, only for
   an accepted key, only once per key.  Python _settle() does this
   for all owners in one pass at job completion; settling per
   execution here makes the no-double-settle check explicit. *)
let total_weight (s:state) : nat =
  sum_nat (L.map (fun r -> r.r_weight) s.accepted)

let share_of (s:state) (r:record_) : nat =
  if total_weight s = 0 then 0
  else s.escrow * r.r_weight / total_weight s

let settle_one (s:state) (k:nat & nat) : state & outcome =
  if s.phase <> Done then (s, NoOp)
  else if L.mem k s.settled_keys then (s, NoOp)
  else match find_rec s.accepted k with
       | None -> (s, NoOp)
       | Some r ->
           let amt = if share_of s r <= s.remaining
                     then share_of s r else s.remaining in
           ({ s with paid = s.paid + amt;
                     remaining = s.remaining - amt;
                     settled_keys = k :: s.settled_keys },
            PaidOut)


let rec lemma_memP_map_key (l:list record_) (r:record_)
  : Lemma (requires L.memP r l)
          (ensures L.mem (key_of r) (L.map key_of l)) =
  match l with
  | [] -> ()
  | r0 :: tl ->
      if key_of r0 = key_of r then ()
      else lemma_memP_map_key tl r

let lemma_settle_one_wf (s:state) (k:nat & nat)
  : Lemma (requires wf s)
          (ensures wf (fst (settle_one s k))) =
  if s.phase <> Done then ()
  else if L.mem k s.settled_keys then ()
  else match find_rec s.accepted k with
       | None -> ()
       | Some r ->
           lemma_find_rec_some s.accepted k r;
           lemma_memP_map_key s.accepted r;
           L.noRepeats_cons k s.settled_keys

(* Finish settlement once every accepted key is settled: division
   dust (escrow - sum of floor shares) is refunded to the buyer,
   nothing is burned or left behind. *)
let all_settled (s:state) : bool =
  L.for_all (fun k -> L.mem k s.settled_keys) (accepted_keys s)

let finish_settlement (s:state) : state & outcome =
  if s.phase <> Done then (s, NoOp)
  else if not (all_settled s) then (s, NoOp)
  else ({ s with refunded = s.refunded + s.remaining;
                 remaining = 0; phase = Settled }, Closed)

let lemma_finish_settlement_wf (s:state)
  : Lemma (requires wf s)
          (ensures wf (fst (finish_settlement s))) = ()

(* ---------- event sequences: the whole machine ---------- *)

type event =
  | EvSubmit : miner -> bytes -> bytes -> hash -> hash -> event
  | EvSkipAudit : event
  | EvAudit : bytes -> event
  | EvReassign : miner -> event
  | EvFail : event
  | EvRefund : event
  | EvSettle : (nat & nat) -> event
  | EvFinish : event

let step_event (s:state) (e:event) : state & outcome =
  match e with
  | EvSubmit m inp out cp ch -> submit s m inp out cp ch
  | EvSkipAudit -> skip_audit s
  | EvAudit recomputed -> audit s recomputed
  | EvReassign alt -> reassign s alt
  | EvFail -> fail s
  | EvRefund -> refund s
  | EvSettle k -> settle_one s k
  | EvFinish -> finish_settlement s

let lemma_step_event_wf (s:state) (e:event)
  : Lemma (requires wf s) (ensures wf (fst (step_event s e))) =
  match e with
  | EvSubmit m inp out cp ch -> lemma_submit_wf s m inp out cp ch
  | EvSkipAudit -> lemma_skip_audit_wf s
  | EvAudit recomputed -> lemma_audit_wf s recomputed
  | EvReassign alt -> lemma_reassign_wf s alt
  | EvFail -> lemma_fail_wf s
  | EvRefund -> lemma_refund_wf s
  | EvSettle k -> lemma_settle_one_wf s k
  | EvFinish -> lemma_finish_settlement_wf s

let rec run (s:state) (es:list event)
  : Tot state (decreases es) =
  match es with
  | [] -> s
  | e :: tl -> run (fst (step_event s e)) tl

let rec lemma_run_wf (s:state) (es:list event)
  : Lemma (requires wf s) (ensures wf (run s es))
          (decreases es) =
  match es with
  | [] -> ()
  | e :: tl ->
      lemma_step_event_wf s e;
      lemma_run_wf (fst (step_event s e)) tl


(* Job parameters never change after creation. *)
let lemma_step_event_preserves_params (s:state) (e:event)
  : Lemma ((fst (step_event s e)).escrow == s.escrow /\
           (fst (step_event s e)).bonds0 == s.bonds0 /\
           (fst (step_event s e)).slash_amt == s.slash_amt /\
           (fst (step_event s e)).n_blocks == s.n_blocks /\
           (fst (step_event s e)).n_steps == s.n_steps /\
           (fst (step_event s e)).layers == s.layers) =
  match e with
  | EvSubmit _ _ _ _ _ -> ()
  | EvSkipAudit -> (match s.pend with | None -> () | Some _ -> ())
  | EvAudit _ -> (match s.pend with | None -> () | Some _ -> ())
  | EvReassign _ -> ()
  | EvFail -> ()
  | EvRefund -> ()
  | EvSettle _ -> ()
  | EvFinish -> ()

let rec lemma_run_preserves_params (s:state) (es:list event)
  : Lemma (ensures (run s es).escrow == s.escrow /\
                   (run s es).bonds0 == s.bonds0)
          (decreases es) =
  match es with
  | [] -> ()
  | e :: tl ->
      lemma_step_event_preserves_params s e;
      lemma_run_preserves_params (fst (step_event s e)) tl

(* ================================================================
   Headline theorems
   ================================================================ *)

(* T6 (conservation) + T1 (never overpay): in every reachable
   state, paid + refunded + remaining == escrow and
   slashed + locked bonds == initial bonds.  Money only moves
   escrow -> miners / buyer and bonds -> buyer; nothing is created,
   destroyed, or burned.  In particular paid <= escrow always. *)
let theorem_conservation (s:state)
  : Lemma (requires wf s)
          (ensures s.paid + s.refunded + s.remaining == s.escrow /\
                   s.slashed + sum_bonds s.bonds == s.bonds0 /\
                   s.paid <= s.escrow /\ s.refunded <= s.escrow /\
                   s.slashed <= s.bonds0) = ()

let theorem_run_conservation
      (escrow slash_amt:nat) (bonds:list (miner & nat))
      (layers:list nat{Cons? layers}) (assigned:list miner)
      (n_steps:nat) (es:list event)
  : Lemma (requires L.length assigned == L.length layers)
          (ensures (let s = run (create escrow slash_amt bonds
                                        layers assigned n_steps)
                                es in
                    s.paid + s.refunded + s.remaining == escrow /\
                    s.slashed + sum_bonds s.bonds ==
                      sum_bonds bonds /\
                    s.paid <= escrow)) =
  lemma_create_wf escrow slash_amt bonds layers assigned n_steps;
  lemma_run_wf (create escrow slash_amt bonds layers assigned
                       n_steps) es;
  lemma_run_preserves_params
    (create escrow slash_amt bonds layers assigned n_steps) es

(* Terminal states leave nothing behind: settled job has paid +
   refunded (dust) == escrow exactly; refunded job likewise. *)
let theorem_terminal_exact (s:state)
  : Lemma (requires wf s /\
                    (s.phase == Settled \/ s.phase == Refunded))
          (ensures s.remaining == 0 /\
                   s.paid + s.refunded == s.escrow) = ()

(* T1, arithmetic form: the proportional shares of all accepted
   block executions (layers x steps) sum to at most the escrow.
   The shortfall is division dust, refunded by finish_settlement. *)
let theorem_shares_le_escrow (s:state)
  : Lemma (requires total_weight s > 0)
          (ensures sum_shares s.escrow (total_weight s)
                     (L.map (fun r -> r.r_weight) s.accepted)
                   <= s.escrow) =
  lemma_sum_shares_le s.escrow
    (L.map (fun r -> r.r_weight) s.accepted)

(* T2: detected cheat is slashed exactly the agreed amount
   (when the locked bond covers it), the cheater's bond drops by
   that amount, the block is not accepted, cursor does not move,
   nothing is paid for the cheating submission. *)
let theorem_cheat_slashed_exact (s:state) (recomputed:bytes)
                                (p:pending)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    chain_hash p.p_prev s.blk p.p_inp recomputed
                      <> p.p_hash /\
                    bond_of s.bonds p.p_miner >= s.slash_amt)
          (ensures (let (s', o) = audit s recomputed in
                    o == CheatDetected /\
                    s'.slashed == s.slashed + s.slash_amt /\
                    bond_of s'.bonds p.p_miner ==
                      bond_of s.bonds p.p_miner - s.slash_amt /\
                    s'.accepted == s.accepted /\
                    s'.paid == s.paid /\
                    s'.step == s.step /\ s'.blk == s.blk /\
                    L.mem p.p_miner s'.cheats)) =
  lemma_bond_of_set_same s.bonds p.p_miner
    (bond_of s.bonds p.p_miner - s.slash_amt)

(* T2, capped form: if the locked bond is smaller than the agreed
   slash, the whole bond is taken and nothing more. *)
let theorem_cheat_slashed_capped (s:state) (recomputed:bytes)
                                 (p:pending)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    chain_hash p.p_prev s.blk p.p_inp recomputed
                      <> p.p_hash /\
                    bond_of s.bonds p.p_miner < s.slash_amt)
          (ensures (let (s', o) = audit s recomputed in
                    o == CheatDetected /\
                    s'.slashed ==
                      s.slashed + bond_of s.bonds p.p_miner /\
                    bond_of s'.bonds p.p_miner == 0)) =
  lemma_bond_of_set_same s.bonds p.p_miner 0

(* Other miners' bonds are untouched by a slash. *)
let theorem_cheat_other_bonds_untouched (s:state)
                                        (recomputed:bytes)
                                        (p:pending) (m:miner)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    chain_hash p.p_prev s.blk p.p_inp recomputed
                      <> p.p_hash /\ m <> p.p_miner)
          (ensures bond_of (fst (audit s recomputed)).bonds m ==
                   bond_of s.bonds m) =
  let locked = bond_of s.bonds p.p_miner in
  let slash = if s.slash_amt <= locked then s.slash_amt
              else locked in
  lemma_bond_of_set_other s.bonds p.p_miner m (locked - slash)

(* After a cheat, reassigning to a different miner really moves
   the block off the cheater. *)
let theorem_cheat_then_reassign (s:state) (recomputed:bytes)
                                (p:pending) (alt:miner)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    chain_hash p.p_prev s.blk p.p_inp recomputed
                      <> p.p_hash /\ alt <> p.p_miner)
          (ensures (let s1 = fst (audit s recomputed) in
                    let (s2, o) = reassign s1 alt in
                    o == Reassigned /\
                    nth_miner s2.assigned s2.blk 0 == alt /\
                    nth_miner s2.assigned s2.blk 0 <> p.p_miner)) =
  lemma_audit_wf s recomputed;
  lemma_nth_set_same (fst (audit s recomputed)).assigned s.blk alt 0

(* T3: honest miner is never slashed.  If the recomputed output
   equals the submitted output, the audit passes, bonds and the
   slashed total are unchanged, and the block is accepted. *)
let theorem_honest_not_slashed (s:state) (p:pending)
  : Lemma (requires wf s /\ s.pend == Some p)
          (ensures (let (s', o) = audit s p.p_out in
                    o == AuditOk /\
                    s'.bonds == s.bonds /\
                    s'.slashed == s.slashed /\
                    s'.cheats == s.cheats /\
                    L.length s'.accepted ==
                      L.length s.accepted + 1)) = ()

(* The audit comparison is exact, modulo axiom A1: hash match
   implies the recomputed output is byte-identical to the
   submitted output... *)
let theorem_audit_match_implies_same_output (s:state)
                                            (recomputed:bytes)
                                            (p:pending)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    chain_hash p.p_prev s.blk p.p_inp recomputed
                      == p.p_hash)
          (ensures recomputed == p.p_out) =
  lemma_chain_hash_inj_out p.p_prev s.blk p.p_inp recomputed p.p_out

(* ...and any deviation, even one bit, is caught when audited:
   a recomputed output different from the submitted one cannot
   produce a matching chain hash (A1), so the audit slashes. *)
let theorem_deviation_caught (s:state) (recomputed:bytes)
                             (p:pending)
  : Lemma (requires wf s /\ s.pend == Some p /\
                    recomputed <> p.p_out)
          (ensures snd (audit s recomputed) == CheatDetected) =
  if chain_hash p.p_prev s.blk p.p_inp recomputed == p.p_hash
  then theorem_audit_match_implies_same_output s recomputed p

(* T4: hash-chain-inconsistent submissions are rejected with the
   state completely unchanged -- wrong prev-hash (does not extend
   the chain) or wrong claimed hash (does not match the output).
   A rejected submission records nothing and can never be settled
   (theorem_unaccepted_never_paid). *)
let theorem_bad_prev_rejected (s:state) (m:miner) (inp out:bytes)
                              (claimed_prev claimed_hash:hash)
  : Lemma (requires claimed_prev <> s.chain_head)
          (ensures submit s m inp out claimed_prev claimed_hash
                     == (s, Rejected)) = ()

let theorem_bad_hash_rejected (s:state) (m:miner) (inp out:bytes)
                              (claimed_prev claimed_hash:hash)
  : Lemma (requires claimed_hash <>
                      chain_hash s.chain_head s.blk inp out)
          (ensures submit s m inp out claimed_prev claimed_hash
                     == (s, Rejected)) = ()

let theorem_wrong_miner_rejected (s:state) (m:miner)
                                 (inp out:bytes)
                                 (claimed_prev claimed_hash:hash)
  : Lemma (requires s.phase == Running /\ None? s.pend /\
                    m <> nth_miner s.assigned s.blk 0)
          (ensures submit s m inp out claimed_prev claimed_hash
                     == (s, Rejected)) = ()

(* Nothing settles before the job is Done, and a (step,block) that
   was never accepted -- e.g. a rejected or cheating submission --
   can never be paid. *)
let theorem_no_pay_before_done (s:state) (k:nat & nat)
  : Lemma (requires s.phase <> Done)
          (ensures settle_one s k == (s, NoOp)) = ()

let theorem_unaccepted_never_paid (s:state) (k:nat & nat)
  : Lemma (requires wf s /\ ~(L.mem k (accepted_keys s)))
          (ensures settle_one s k == (s, NoOp)) =
  if s.phase <> Done then ()
  else if L.mem k s.settled_keys then ()
  else match find_rec s.accepted k with
       | None -> ()
       | Some r ->
           lemma_find_rec_some s.accepted k r;
           lemma_memP_map_key s.accepted r

(* T5: no double settlement.  Settling the same (step,block) key
   twice: the second attempt is a no-op and pays nothing.  The
   settled-keys list itself never contains a duplicate. *)
let theorem_no_double_settle (s:state) (k:nat & nat)
  : Lemma (requires wf s)
          (ensures (let (s1, o1) = settle_one s k in
                    let (s2, o2) = settle_one s1 k in
                    o1 == PaidOut ==>
                    o2 == NoOp /\ s2 == s1 /\ s2.paid == s1.paid)) =
  lemma_settle_one_wf s k

let theorem_settled_keys_unique (s:state)
  : Lemma (requires wf s)
          (ensures L.noRepeats s.settled_keys) = ()

(* Each (step,block) is accepted at most once, so a cheat followed
   by reassignment and redo cannot double-count weight in the
   settlement split. *)
let theorem_accepted_once (s:state)
  : Lemma (requires wf s)
          (ensures L.noRepeats (accepted_keys s)) = ()

(* A single settlement pays at most the block's proportional share
   and at most what remains in escrow. *)
let theorem_settle_amount_bounded (s:state) (k:nat & nat)
                                  (r:record_)
  : Lemma (requires wf s /\ find_rec s.accepted k == Some r)
          (ensures (let (s', o) = settle_one s k in
                    o == PaidOut ==>
                    s'.paid - s.paid <= share_of s r /\
                    s'.paid - s.paid <= s.remaining /\
                    s'.paid <= s.escrow)) = ()
