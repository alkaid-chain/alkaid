use alkaid_chain::codec::*;
use alkaid_chain::crypto::{to_hex, Keypair};
use alkaid_chain::gateway::{submit_settlement, CompletedTask};
use alkaid_chain::node::{gossip_block, serve_p2p, sync_with_peer, Node};
use alkaid_chain::rpc::{rpc_call, serve_rpc};
use alkaid_chain::{AcuBalance, Chain, SignedBlock, SignedTx, Tx, TxError};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("alkaid-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn replay_attack_rejected() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let mut c = Chain::genesis(vec![v.account()], &[(u.account(), AcuBalance::from_micro(1_000_000))]);
    let stx = SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(100) });
    c.produce_signed_block(&v, vec![stx.clone()]).unwrap();
    // same signed tx again: nonce consumed
    assert_eq!(c.produce_signed_block(&v, vec![stx]).unwrap_err(), TxError::BadNonce);
}

#[test]
fn tampered_tx_rejected() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let mut c = Chain::genesis(vec![v.account()], &[(u.account(), AcuBalance::from_micro(1_000_000))]);
    let mut stx = SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(100) });
    if let Tx::Transfer { amount, .. } = &mut stx.tx { *amount = AcuBalance::from_micro(999_999); }
    assert_eq!(c.produce_signed_block(&v, vec![stx]).unwrap_err(), TxError::BadSignature);
    // signer mismatch: m signs u's transfer
    let stx2 = SignedTx::sign(&m, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(1) });
    assert_eq!(c.produce_signed_block(&v, vec![stx2]).unwrap_err(), TxError::SignerMismatch);
}

#[test]
fn restart_recovery_from_block_log() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let dir = tmpdir("restart");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000))];
    {
        let mut n = Node::open(dir.clone(), vec![v.account()], alloc.clone(), Some(v.clone())).unwrap();
        n.submit_tx(SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(12345) })).unwrap();
        n.produce().unwrap();
        n.produce().unwrap();
        assert_eq!(n.chain.state.height, 2);
    }
    let n2 = Node::open(dir.clone(), vec![v.account()], alloc, Some(v)).unwrap();
    assert_eq!(n2.chain.state.height, 2);
    assert_eq!(n2.chain.state.balance(&m.account()), 12345);
    assert_eq!(n2.chain.state.nonce(&u.account()), 1);
    assert!(n2.chain.state.check_conservation());
}

#[test]
fn double_sign_detected_and_slashable() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000)), (v.account(), AcuBalance::from_micro(1_000_000))];
    let mut c = Chain::genesis(vec![v.account()], &alloc);
    // validator stakes first (signed by v, block by v)
    c.produce_signed_block(&v, vec![
        SignedTx::sign(&v, 0, Tx::Stake { who: v.account(), amount: AcuBalance::from_micro(500_000) }),
    ]).unwrap();
    let b_a = c.produce_signed_block(&v, vec![]).unwrap();
    // competing block at same height, different content, same validator
    let competing = SignedBlock::sign(&v, alkaid_chain::Block {
        height: b_a.block.height,
        parent_hash: b_a.block.parent_hash,
        validator: v.account(),
        txs: vec![SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: v.account(), amount: AcuBalance::from_micro(1) })],
    });
    assert_eq!(c.accept_block(competing).unwrap_err(), TxError::DoubleSign);
    assert_eq!(c.evidence.len(), 1);
    // slash via validator-signed system tx
    c.produce_signed_block(&v, vec![
        SignedTx::sign(&v, 1, Tx::Slash { who: v.account(), amount: AcuBalance::from_micro(500_000) }),
    ]).unwrap();
    assert_eq!(c.state.stake(&v.account()), 0);
    assert!(c.state.check_conservation());
}

#[test]
fn fork_choice_longer_chain_wins() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000))];
    let mut a = Chain::genesis(vec![v.account()], &alloc);
    a.produce_signed_block(&v, vec![]).unwrap();
    let mut b = Chain::genesis(vec![v.account()], &alloc);
    b.produce_signed_block(&v, vec![
        SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(777) }),
    ]).unwrap();
    b.produce_signed_block(&v, vec![]).unwrap();
    // a is shorter; sync_from b's blocks adopts
    assert!(a.sync_from(&alloc, b.blocks.clone()).unwrap());
    assert_eq!(a.state.height, 2);
    assert_eq!(a.state.balance(&m.account()), 777);
    // shorter/equal does not replace
    assert!(!a.sync_from(&alloc, b.blocks.clone()).unwrap());
}

#[test]
fn codec_roundtrip() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u");
    let mut c = Chain::genesis(vec![v.account()], &[(u.account(), AcuBalance::from_micro(1000))]);
    let sb = c.produce_signed_block(&v, vec![
        SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: v.account(), amount: AcuBalance::from_micro(5) }),
    ]).unwrap();
    let decoded = decode_signed_block(&encode_signed_block(&sb)).unwrap();
    assert_eq!(decoded, sb);
    assert!(decoded.verify());
}

#[test]
fn two_node_sync_and_rpc_and_gateway() {
    std::env::set_var("ALKAID_ALLOW_PRODUCE", "1");
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let alloc = vec![(u.account(), AcuBalance::from_micro(100_000_000)), (m.account(), AcuBalance::from_micro(10_000_000))];
    let dir_a = tmpdir("node-a"); let dir_b = tmpdir("node-b");
    let node_a = Arc::new(Mutex::new(
        Node::open(dir_a, vec![v.account()], alloc.clone(), Some(v.clone())).unwrap()));
    let node_b = Arc::new(Mutex::new(
        Node::open(dir_b, vec![v.account()], alloc.clone(), None).unwrap()));

    // A produces 2 blocks (register model + stake, empty)
    {
        let mut a = node_a.lock().unwrap();
        a.submit_tx(SignedTx::sign(&v, 0, Tx::RegisterModel { model_id: 2,
            params: alkaid_chain::vuc::ModelRef { version: 1,
                total_params: 32_000_000_000, moe_active_permille: 125,
                attn_flops_per_token: 0, precision_tier: 2, weights_hash: [3; 32] } })).unwrap();
        a.submit_tx(SignedTx::sign(&m, 0, Tx::RegisterMiner { who: m.account(), stake_amount: AcuBalance::from_micro(5_000_000), gpu_tier: 1 })).unwrap();
        a.produce().unwrap();
        a.produce().unwrap();
    }
    // serve A p2p + rpc, B syncs from A
    let a2 = node_a.clone();
    std::thread::spawn(move || { let _ = serve_p2p("127.0.0.1:19101", a2); });
    let a3 = node_a.clone();
    std::thread::spawn(move || { let _ = serve_rpc("127.0.0.1:19102", a3); });
    std::thread::sleep(Duration::from_millis(300));
    sync_with_peer("127.0.0.1:19101", &node_b).unwrap();
    assert_eq!(node_b.lock().unwrap().chain.state.height, 2);

    // gateway settlement via RPC to A: cin task fields
    let resp = submit_settlement("127.0.0.1:19102", &u, &CompletedTask {
        cin_task_id: "task-abc-123".into(),
        model: "qwen3-32b-a3b".into(),
        model_version: 1,
        miner_account: m.account(),
        miner_reputation: 0.95,
        in_tokens: 0,
        out_tokens: 1000,
        model_match: true,
        verified: true,
        quality_permille: 1000,
        delivery_permille: 1000,
        payment: AcuBalance::from_micro(200_000),
    }).unwrap();
    assert_eq!(resp["result"]["accepted"], json!(true), "{resp}");

    // produce via RPC, gossip block to B's p2p
    let b2 = node_b.clone();
    std::thread::spawn(move || { let _ = serve_p2p("127.0.0.1:19103", b2); });
    std::thread::sleep(Duration::from_millis(200));
    let prod = rpc_call("127.0.0.1:19102", "alkaid_produceBlock", json!({})).unwrap();
    assert_eq!(prod["result"]["height"], json!(3), "{prod}");
    let sb = node_a.lock().unwrap().chain.blocks.last().unwrap().clone();
    gossip_block("127.0.0.1:19103", &sb).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let b = node_b.lock().unwrap();
    assert_eq!(b.chain.state.height, 3);
    assert!(b.chain.state.balance(&m.account()) > 5_000_000, "miner earned via gateway settlement");
    // VUC: 32B MoE active 4B x 1000 tok => C_ref 8e12 => W = 0.000008 ACU = 8 micro-ACU workload
    assert_eq!(b.chain.state.total_workload, 8);
    assert!(b.chain.state.check_conservation());
    drop(b);

    // RPC queries
    let bal = rpc_call("127.0.0.1:19102", "alkaid_balance",
        json!({ "account": to_hex(&m.account()) })).unwrap();
    assert!(bal["result"]["balance"].as_i64().unwrap() > 5_000_000);
    let blk = rpc_call("127.0.0.1:19102", "alkaid_block", json!({ "height": 3 })).unwrap();
    assert_eq!(blk["result"]["tx_count"], json!(2)); // escrow + settle
}

#[test]
fn flop_fee_split_and_block_reward_and_register() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let mut c = Chain::genesis(vec![v.account()], &[(u.account(), AcuBalance::from_micro(10_000_000)), (m.account(), AcuBalance::from_micro(1_000_000))]);
    c.produce_signed_block(&v, vec![
        SignedTx::sign(&m, 0, Tx::RegisterMiner { who: m.account(), stake_amount: AcuBalance::from_micro(500_000), gpu_tier: 3090 }),
    ]).unwrap();
    assert_eq!(c.state.miners.get(&m.account()), Some(&3090));
    c.produce_signed_block(&v, vec![
        SignedTx::sign(&v, 0, Tx::RegisterModel { model_id: 1,
            params: alkaid_chain::vuc::ModelRef { version: 1,
                total_params: 7_000_000_000, moe_active_permille: 1000,
                attn_flops_per_token: 0, precision_tier: 1, weights_hash: [7; 32] } }),
    ]).unwrap();
    // VUC settle: escrow P_bid=2000 -> miner 1700, protocol 300 (half burned)
    c.produce_signed_block(&v, vec![
        SignedTx::sign(&u, 0, Tx::EscrowTask { task_id: 1, payer: u.account(), amount: AcuBalance::from_micro(2000), deadline_height: 0 }),
        SignedTx::sign(&u, 1, Tx::SettleInference {
            task_id: 1, payer: u.account(), miner: m.account(), model_match: true,
            miner_rep_permille: 900, model_id: 1, model_version: 1,
            in_tokens: 0, out_tokens: 1000, verified: true,
            quality_permille: 1000, delivery_permille: 1000, payment: AcuBalance::from_micro(2000) }),
    ]).unwrap();
    assert_eq!(c.state.balance(&v.account()), 150);
    assert_eq!(c.state.total_workload, 14);
    // testnet zero issuance budget: block reward rejected outright
    assert!(c.state.distribute_block_reward(AcuBalance::from_micro(100), m.account(), v.account(), u.account()).is_err());
    // subsidy capped by irreversible fees (150 burned): 100 ok, split 75/10/10/5
    c.state.period_budget = AcuBalance::from_micro(1_000_000);
    let (mm, vv, aa, st) = c.state.distribute_block_reward(AcuBalance::from_micro(100), m.account(), v.account(), u.account()).unwrap();
    assert_eq!((mm, vv, aa, st), (AcuBalance::from_micro(75), AcuBalance::from_micro(10), AcuBalance::from_micro(10), AcuBalance::from_micro(5)));
    assert!(c.state.check_conservation());
}

#[test]
fn faucet_disabled() {
    let v = Keypair::dev("v"); let u = Keypair::dev("u");
    let dir = tmpdir("faucet");
    let node = Arc::new(Mutex::new(Node::open(dir, vec![v.account()],
        vec![(v.account(), AcuBalance::from_micro(10_000_000_000))], Some(v.clone())).unwrap()));
    let n2 = node.clone();
    std::thread::spawn(move || { let _ = serve_rpc("127.0.0.1:19104", n2); });
    std::thread::sleep(Duration::from_millis(300));
    let r1 = rpc_call("127.0.0.1:19104", "alkaid_faucet", json!({ "account": to_hex(&u.account()) })).unwrap();
    assert!(r1.get("error").is_some(), "faucet disabled: {r1}");
    assert!(r1["error"]["message"].as_str().unwrap().contains("faucet disabled"), "{r1}");
    let bal = rpc_call("127.0.0.1:19104", "alkaid_balance", json!({ "account": to_hex(&u.account()) })).unwrap();
    assert_eq!(bal["result"]["balance"], json!(0), "no free ACU issued: {bal}");
    assert_eq!(bal["result"]["redeemable"], json!(0));
    let stats = rpc_call("127.0.0.1:19104", "alkaid_stats", json!({})).unwrap();
    assert_eq!(stats["result"]["height"], json!(0), "{stats}");
    let orders = rpc_call("127.0.0.1:19104", "alkaid_orders", json!({})).unwrap();
    // no official anchor/reference price is published anymore
    assert!(orders["result"].get("reference_energy_per_acu").is_none(), "{orders}");
    assert!(orders["result"]["floor_price_micro_per_acu"].is_null(), "{orders}");
    assert_eq!(orders["result"]["orders"].as_array().unwrap().len(), 0);
    let trades = rpc_call("127.0.0.1:19104", "alkaid_trades", json!({})).unwrap();
    assert_eq!(trades["result"]["trades"].as_array().unwrap().len(), 0);
    assert!(trades["result"]["last_price_micro_per_acu"].is_null(), "{trades}");
}

#[test]
fn snapshot_prune_and_restart_recovery() {
    std::env::set_var("ALKAID_SNAPSHOT_EVERY", "5");
    std::env::set_var("ALKAID_LOG_KEEP", "3");
    let v = Keypair::dev("v"); let u = Keypair::dev("u"); let m = Keypair::dev("m");
    let dir = tmpdir("snapshot");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000))];
    {
        let mut n = Node::open(dir.clone(), vec![v.account()], alloc.clone(), Some(v.clone())).unwrap();
        n.submit_tx(SignedTx::sign(&u, 0, Tx::Transfer { from: u.account(), to: m.account(), amount: AcuBalance::from_micro(777) })).unwrap();
        for _ in 0..12 { n.produce().unwrap(); }
        assert_eq!(n.chain.state.height, 12);
    }
    assert!(dir.join("snapshot.json").exists(), "snapshot written at height 10");
    let log_lines = std::fs::read_to_string(dir.join("blocks.log")).unwrap().lines().count();
    assert!(log_lines <= 5, "log pruned, got {log_lines} lines");
    let mut n2 = Node::open(dir.clone(), vec![v.account()], alloc, Some(v)).unwrap();
    assert_eq!(n2.chain.state.height, 12);
    assert_eq!(n2.chain.state.balance(&m.account()), 777);
    assert_eq!(n2.chain.state.nonce(&u.account()), 1);
    assert!(n2.chain.state.check_conservation());
    // chain continues from snapshot tip
    n2.produce().unwrap();
    assert_eq!(n2.chain.state.height, 13);
    std::env::remove_var("ALKAID_SNAPSHOT_EVERY");
    std::env::remove_var("ALKAID_LOG_KEEP");
}

#[test]
fn m14_snapshot_signature_and_tamper_rejected() {
    use alkaid_chain::node::{chain_from_snapshot, snapshot_json_signed};
    let v = Keypair::dev("batch5-validator");
    let u = Keypair::dev("batch5-user");
    let mut c = Chain::genesis(vec![v.account()],
        &[(u.account(), AcuBalance::from_micro(50_000))]);
    c.produce_block(vec![]).unwrap();
    let snap = snapshot_json_signed(&c, Some(&v));
    assert!(snap["state_hash"].is_string() && snap["signature"].is_string());
    let restored = chain_from_snapshot(&snap, vec![v.account()]).unwrap();
    assert_eq!(restored.state.balance(&u.account()), 50_000);
    // tamper a balance: hash mismatch -> rejected
    let mut bad = snap.clone();
    bad["balances"][alkaid_chain::crypto::to_hex(&u.account())] =
        serde_json::json!(999_999);
    assert!(chain_from_snapshot(&bad, vec![v.account()]).is_none());
    // redeemable > balance invariant (recompute hash, no signature)
    let mut bad2 = snap.clone();
    bad2.as_object_mut().unwrap().remove("signature");
    bad2.as_object_mut().unwrap().remove("signer");
    bad2["redeemable"][alkaid_chain::crypto::to_hex(&u.account())] =
        serde_json::json!(60_000);
    let mut bare = bad2.clone();
    bare.as_object_mut().unwrap().remove("state_hash");
    bad2["state_hash"] = serde_json::json!(alkaid_chain::crypto::to_hex(
        &alkaid_chain::crypto::sha256(
            serde_json::to_string(&bare).unwrap().as_bytes())));
    assert!(chain_from_snapshot(&bad2, vec![v.account()]).is_none());
}

#[test]
fn legacy_sell_order_bytes_and_snapshot_replay() {
    use alkaid_chain::node::{chain_from_snapshot, snapshot_json_signed};
    // Historical PlaceSellOrder wire bytes (tag 12, old field name):
    // layout must decode to the same raw price under price_micro.
    let seller = [9u8; 32];
    let mut raw = vec![12u8];
    raw.extend_from_slice(&7u64.to_le_bytes());
    raw.extend_from_slice(&seller);
    raw.extend_from_slice(&2000i64.to_le_bytes());
    raw.extend_from_slice(&10_000i64.to_le_bytes()); // legacy raw value
    let mut r = Reader::new(&raw);
    let tx = decode_tx(&mut r).unwrap();
    assert!(r.done());
    match tx {
        Tx::PlaceSellOrder { order_id, amount, price_micro, .. } => {
            assert_eq!((order_id, amount.micro(), price_micro), (7, 2000, 10_000));
        }
        other => panic!("unexpected tx {other:?}"),
    }
    // re-encoding is byte-identical (block hashes / signatures stable)
    let mut w = Writer(Vec::new());
    encode_tx(&tx, &mut w);
    assert_eq!(w.0, raw);

    // Legacy snapshot: sell order under the pre-rename key, no
    // trade_history key at all -> loads, price preserved raw.
    let v = Keypair::dev("legacy-validator");
    let u = Keypair::dev("legacy-seller");
    let mut c = Chain::genesis(vec![v.account()],
        &[(u.account(), AcuBalance::from_micro(50_000))]);
    c.state.sell_orders.insert(3,
        (u.account(), AcuBalance::from_micro(1000),
         AcuBalance::from_micro(1000), 10_000));
    // conservation: escrowed 1000 came out of the balance
    *c.state.balances.get_mut(&u.account()).unwrap() =
        AcuBalance::from_micro(49_000);
    let mut snap = snapshot_json_signed(&c, Some(&v));
    // rewrite to the legacy shape, re-hash and RE-SIGN
    // (S-fix #13: unsigned snapshots no longer load)
    {
        let obj = snap.as_object_mut().unwrap();
        obj.remove("signature"); obj.remove("signer");
        obj.remove("trade_history"); obj.remove("state_hash");
        let order = &mut obj["sell_orders"][0];
        let price = order["price_micro"].take();
        let o = order.as_object_mut().unwrap();
        o.remove("price_micro"); o.remove("price");
        o.insert("price_energy_milli".into(), price);
    }
    let canon = serde_json::to_string(&snap).unwrap();
    let hash = alkaid_chain::crypto::sha256(canon.as_bytes());
    snap["state_hash"] = json!(to_hex(&hash));
    let mut msg = b"ALKAID-SNAPSHOT-v2".to_vec();
    msg.extend_from_slice(&hash);
    snap["signer"] = json!(to_hex(&v.account()));
    snap["signature"] = json!(to_hex(&v.sign(&msg)));
    let restored = chain_from_snapshot(&snap, vec![v.account()])
        .expect("legacy-shape signed snapshot must load");
    assert_eq!(restored.state.sell_orders[&3].3, 10_000);
    assert!(restored.state.trade_history.is_empty());
    assert!(restored.state.check_conservation());
}

#[test]
fn trade_history_snapshot_roundtrip() {
    use alkaid_chain::node::{chain_from_snapshot, snapshot_json_signed};
    let v = Keypair::dev("trade-validator");
    let s = Keypair::dev("trade-seller");
    let b = Keypair::dev("trade-buyer");
    let mut c = Chain::genesis(vec![v.account()],
        &[(s.account(), AcuBalance::from_micro(50_000))]);
    c.produce_block(vec![Tx::MarkRedeemable {
        who: s.account(), amount: AcuBalance::from_micro(5000) }]).unwrap();
    c.produce_block(vec![Tx::PlaceSellOrder { order_id: 1,
        seller: s.account(), amount: AcuBalance::from_micro(2000),
        price_micro: 34_000_000 }]).unwrap();
    c.produce_block(vec![Tx::FillSellOrder {
        order_id: 1, buyer: b.account() }]).unwrap();
    assert_eq!(c.state.trade_history.len(), 1);
    let snap = snapshot_json_signed(&c, Some(&v));
    let restored = chain_from_snapshot(&snap, vec![v.account()]).unwrap();
    assert_eq!(restored.state.trade_history, c.state.trade_history);
    assert_eq!(restored.state.balance(&b.account()), 2000);
    assert!(restored.state.check_conservation());
}

// ---- S-fix attack regressions (IMPROVEMENTS.md 2,3,4,12,13,14) ----

#[test]
fn sfix_from_hex_non_ascii_no_panic() {
    use alkaid_chain::crypto::from_hex;
    // original: &s[i..i+2] panicked on char boundary while the
    // node Mutex was held -> poisoned lock, node bricked.
    assert!(from_hex("éé").is_none());
    assert!(from_hex("abé").is_none());
    assert!(from_hex("zz").is_none());
    assert_eq!(from_hex("Ab01").unwrap(), vec![0xab, 0x01]);
}

#[test]
fn sfix_unauthenticated_vote_not_persisted() {
    use alkaid_chain::bft::{SignedVote, VoteKind};
    let v = Keypair::dev("sfix-v");
    let attacker = Keypair::dev("sfix-attacker");
    let dir = tmpdir("sfix-vote");
    let alloc = vec![(v.account(), AcuBalance::from_micro(1_000))];
    let mut n = Node::open(dir.clone(), vec![v.account()], alloc,
        Some(v.clone())).unwrap();
    // non-validator vote: rejected, nothing on disk
    let sv = SignedVote::sign(&attacker, VoteKind::Prevote, 1, 0, [7u8; 32]);
    assert!(n.add_vote(sv).is_err());
    // validator identity, forged signature: rejected, not persisted
    let mut forged = SignedVote::sign(&v, VoteKind::Prevote, 1, 0, [7u8; 32]);
    forged.sig[0] ^= 1;
    assert!(n.add_vote(forged).is_err());
    let log = dir.join("votes.log");
    let size = std::fs::metadata(&log).map(|m| m.len()).unwrap_or(0);
    assert_eq!(size, 0, "unauthenticated votes reached disk");
}

#[test]
fn sfix_unsigned_snapshot_rejected() {
    use alkaid_chain::node::{chain_from_snapshot, snapshot_json,
        snapshot_json_signed};
    let v = Keypair::dev("sfix-snap-v");
    let u = Keypair::dev("sfix-snap-u");
    let c = Chain::genesis(vec![v.account()],
        &[(u.account(), AcuBalance::from_micro(50_000))]);
    // unsigned (hash only) and fully unsigned both rejected
    assert!(chain_from_snapshot(&snapshot_json(&c),
        vec![v.account()]).is_none());
    let mut snap = snapshot_json_signed(&c, Some(&v));
    snap.as_object_mut().unwrap().remove("signature");
    assert!(chain_from_snapshot(&snap, vec![v.account()]).is_none());
    // signer outside validator set rejected
    let attacker = Keypair::dev("sfix-snap-attacker");
    let snap2 = snapshot_json_signed(&c, Some(&attacker));
    assert!(chain_from_snapshot(&snap2, vec![v.account()]).is_none());
}

#[test]
fn sfix_mempool_poison_does_not_block_production() {
    let v = Keypair::dev("sfix-mp-v");
    let u = Keypair::dev("sfix-mp-u");
    let m = Keypair::dev("sfix-mp-m");
    let dir = tmpdir("sfix-mempool");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000))];
    let mut n = Node::open(dir, vec![v.account()], alloc,
        Some(v.clone())).unwrap();
    // poison: validly signed but nonce already wrong / overspend,
    // injected straight into mempool (state changed after submit)
    let poison = SignedTx::sign(&u, 99, Tx::Transfer {
        from: u.account(), to: m.account(),
        amount: AcuBalance::from_micro(999_999_999) });
    let good = SignedTx::sign(&u, 0, Tx::Transfer {
        from: u.account(), to: m.account(),
        amount: AcuBalance::from_micro(123) });
    n.mempool.push(poison);
    n.mempool.push(good);
    // original: produce failed forever with the poison restored
    n.produce().unwrap();
    assert_eq!(n.chain.state.balance(&m.account()), 123);
    assert!(n.mempool.is_empty(), "poison evicted, good included");
    n.produce().unwrap(); // next block also fine
}

#[test]
fn sfix_rpc_header_flood_closed() {
    use std::io::{Read, Write};
    let v = Keypair::dev("sfix-rpc-v");
    let dir = tmpdir("sfix-rpc");
    let node = Node::open(dir, vec![v.account()], vec![],
        Some(v)).unwrap();
    let shared = Arc::new(Mutex::new(node));
    // find a free port
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr = format!("127.0.0.1:{port}");
    let n2 = shared.clone();
    let a2 = addr.clone();
    std::thread::spawn(move || { let _ = serve_rpc(&a2, n2); });
    std::thread::sleep(Duration::from_millis(200));
    // Slowloris/header flood: endless headers, no blank line.
    // Server must close after the 16KB header cap, not pin the slot.
    let mut s = std::net::TcpStream::connect(&addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let _ = s.write_all(b"POST / HTTP/1.1\r\n");
    let filler = format!("X-Fill: {}\r\n", "a".repeat(1000));
    for _ in 0..64 {
        if s.write_all(filler.as_bytes()).is_err() { break; }
    }
    let mut buf = [0u8; 64];
    let closed = matches!(s.read(&mut buf), Ok(0) | Err(_));
    assert!(closed, "header flood connection not closed");
    // and the RPC still answers normal requests afterwards
    let r = rpc_call(&addr, "alkaid_height", json!({})).unwrap();
    assert!(r["result"]["height"].is_number(), "{r}");
}

/// Regression (prod 2027-01-01): validator restarting hundreds of
/// blocks behind deadlocked startup sync over unix sockets — page
/// of BLOCK lines vs per-block VOTE replies filled both buffers.
/// Both directions (pull via GETBLOCKS, push via HELLO) must
/// complete a 300-block gap.
#[test]
fn large_gap_sync_no_deadlock() {
    std::env::set_var("ALKAID_ALLOW_PRODUCE", "1");
    let v = Keypair::dev("v");
    let alloc = vec![(v.account(), AcuBalance::from_micro(100_000_000))];
    let node_a = Arc::new(Mutex::new(Node::open(
        tmpdir("gap-a"), vec![v.account()], alloc.clone(),
        Some(v.clone())).unwrap()));
    {
        let mut a = node_a.lock().unwrap();
        for _ in 0..300 { a.produce().unwrap(); }
    }
    let sock_a = format!("unix:{}/gap-a.sock",
        std::env::temp_dir().display());
    let a2 = node_a.clone(); let s2 = sock_a.clone();
    std::thread::spawn(move || { let _ = serve_p2p(&s2, a2); });
    std::thread::sleep(Duration::from_millis(300));

    // Pull: empty B syncs 300 blocks from A.
    let node_b = Arc::new(Mutex::new(Node::open(
        tmpdir("gap-b"), vec![v.account()], alloc.clone(),
        Some(v.clone())).unwrap()));
    sync_with_peer(&sock_a, &node_b).unwrap();
    assert_eq!(node_b.lock().unwrap().chain.state.height, 300);

    // Push: A syncs toward empty C; C asks GETBLOCKS, A pushes.
    // Repeated rounds page through until C catches up.
    let node_c = Arc::new(Mutex::new(Node::open(
        tmpdir("gap-c"), vec![v.account()], alloc.clone(),
        Some(v.clone())).unwrap()));
    let sock_c = format!("unix:{}/gap-c.sock",
        std::env::temp_dir().display());
    let c2 = node_c.clone(); let s3 = sock_c.clone();
    std::thread::spawn(move || { let _ = serve_p2p(&s3, c2); });
    std::thread::sleep(Duration::from_millis(300));
    for _ in 0..40 {
        if node_c.lock().unwrap().chain.state.height >= 300 { break; }
        sync_with_peer(&sock_c, &node_a).unwrap();
    }
    assert_eq!(node_c.lock().unwrap().chain.state.height, 300);
}

#[test]
fn fast_sync_snapshot_fresh_node() {
    // Fresh node (height 0) vs peer 2500 blocks ahead: gap exceeds
    // FAST_SYNC_GAP, so sync must install the signed snapshot and
    // then page the remainder -- not page 2500 blocks 16 at a time,
    // and (prod case) not get stuck below the retained window.
    let v = Keypair::dev("v"); let u = Keypair::dev("u");
    let alloc = vec![(u.account(), AcuBalance::from_micro(1_000_000))];
    let node_a = Arc::new(Mutex::new(Node::open(
        tmpdir("fastsync-a"), vec![v.account()], alloc.clone(),
        Some(v.clone())).unwrap()));
    {
        let mut a = node_a.lock().unwrap();
        for _ in 0..2500 { a.produce().unwrap(); }
        assert_eq!(a.chain.state.height, 2500);
    }
    let sock = format!("unix:{}/fastsync-a.sock",
        std::env::temp_dir().display());
    let a2 = node_a.clone(); let s2 = sock.clone();
    std::thread::spawn(move || { let _ = serve_p2p(&s2, a2); });
    std::thread::sleep(Duration::from_millis(300));
    let dir_b = tmpdir("fastsync-b");
    let node_b = Arc::new(Mutex::new(Node::open(
        dir_b.clone(), vec![v.account()], alloc.clone(),
        Some(v.clone())).unwrap()));
    let t = std::time::Instant::now();
    sync_with_peer(&sock, &node_b).unwrap();
    let elapsed = t.elapsed();
    assert_eq!(node_b.lock().unwrap().chain.state.height, 2500);
    assert!(elapsed < Duration::from_secs(10),
        "fast sync took {elapsed:?}");
    // Snapshot persisted: restart recovers height without peer.
    drop(node_b);
    let n2 = Node::open(dir_b, vec![v.account()], alloc,
        Some(v)).unwrap();
    assert_eq!(n2.chain.state.height, 2500);
}
