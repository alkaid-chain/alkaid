//! BFT finality scenarios: 4 validators (quorum 3), honest rotation,
//! 1 silent / 1 double-signing still finalizes, >1/3 faulty stalls
//! without wrongly finalizing, checkpoints block reorgs, and a real
//! 4-node TCP gossip run with restart recovery from votes.log.
use alkaid_chain::bft::{BftError, FinalityCheckpoint, SignedVote, VoteKind};
use alkaid_chain::crypto::Keypair;
use alkaid_chain::node::{gossip_block, gossip_vote, serve_p2p, Node};
use alkaid_chain::rpc::{rpc_call, serve_rpc};
use alkaid_chain::{AcuBalance, Block, Chain, SignedBlock, SignedTx, Tx, TxError};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn validators() -> Vec<Keypair> {
    (0..4).map(|i| Keypair::dev(&format!("bft-val-{i}"))).collect()
}
fn alloc() -> Vec<(alkaid_chain::AccountId, AcuBalance)> {
    vec![(Keypair::dev("bft-user").account(), AcuBalance::from_micro(1_000_000))]
}
fn chains(kps: &[Keypair]) -> Vec<Chain> {
    let set: Vec<_> = kps.iter().map(|k| k.account()).collect();
    (0..kps.len()).map(|_| Chain::genesis(set.clone(), &alloc())).collect()
}
/// Proposer for next height produces; everyone else accepts.
fn produce_all(cs: &mut [Chain], kps: &[Keypair]) -> SignedBlock {
    let h = cs[0].state.height + 1;
    let p = ((h - 1) as usize) % kps.len();
    let sb = cs[p].produce_signed_block(&kps[p], vec![]).unwrap();
    for (i, c) in cs.iter_mut().enumerate() {
        if i != p { c.accept_block(sb.clone()).unwrap(); }
    }
    sb
}
fn distribute(cs: &mut [Chain], votes: &[SignedVote]) {
    for c in cs.iter_mut() {
        for v in votes { let _ = c.add_vote(v.clone()); }
    }
}
/// prevote -> distribute -> precommit -> distribute, for `voters`.
fn vote_round(cs: &mut [Chain], kps: &[Keypair], voters: &[usize], round: u64) {
    let prevotes: Vec<_> = voters.iter()
        .map(|&i| cs[i].cast_prevote_tip(&kps[i], round).unwrap()).collect();
    distribute(cs, &prevotes);
    let precommits: Vec<_> = voters.iter()
        .map(|&i| cs[i].cast_precommit_tip(&kps[i], round).unwrap()).collect();
    distribute(cs, &precommits);
}

#[test]
fn four_validators_finalize_rotating_heights() {
    let kps = validators();
    let mut cs = chains(&kps);
    for h in 1..=4u64 {
        let sb = produce_all(&mut cs, &kps);
        vote_round(&mut cs, &kps, &[0, 1, 2, 3], 0);
        for c in &cs {
            assert_eq!(c.finalized_height(), h);
            assert_eq!(c.bft.finalized_hash, sb.block.hash());
            let cp = c.bft.checkpoint(h).unwrap();
            assert!(cp.verify(&c.validators), "checkpoint cert verifies standalone");
            assert!(cp.precommits.len() >= 3);
            assert_eq!(FinalityCheckpoint::decode(&cp.encode()).unwrap(), *cp);
        }
    }
}

#[test]
fn one_silent_still_finalizes() {
    let kps = validators();
    let mut cs = chains(&kps);
    produce_all(&mut cs, &kps);
    vote_round(&mut cs, &kps, &[0, 1, 2], 0); // validator 3 silent
    for c in &cs { assert_eq!(c.finalized_height(), 1); }
    // silent validator returns; next height finalizes with all four
    produce_all(&mut cs, &kps);
    vote_round(&mut cs, &kps, &[0, 1, 2, 3], 0);
    for c in &cs { assert_eq!(c.finalized_height(), 2); }
}

#[test]
fn over_one_third_silent_stalls_never_wrongly_finalizes() {
    let kps = validators();
    let mut cs = chains(&kps);
    let sb = produce_all(&mut cs, &kps);
    // 2 of 4 silent (>1/3): only 2 prevotes, no polka, honest
    // precommit is refused by the gadget itself.
    let prevotes: Vec<_> = [0usize, 1].iter()
        .map(|&i| cs[i].cast_prevote_tip(&kps[i], 0).unwrap()).collect();
    distribute(&mut cs, &prevotes);
    assert_eq!(cs[0].cast_precommit_tip(&kps[0], 0), Err(BftError::NoPolka));
    // Even if the two live validators forge precommits directly
    // (Byzantine-style, skipping the polka rule), 2 < quorum 3.
    let forged: Vec<_> = [0usize, 1].iter().map(|&i| SignedVote::sign(
        &kps[i], VoteKind::Precommit, 1, 0, sb.block.hash())).collect();
    distribute(&mut cs, &forged);
    for c in &cs { assert_eq!(c.finalized_height(), 0, "no wrong finality"); }
    // Liveness returns when the silent validators come back.
    vote_round(&mut cs, &kps, &[2, 3], 0);
    let precommits: Vec<_> = [0usize, 1].iter()
        .map(|&i| cs[i].cast_precommit_tip(&kps[i], 0).unwrap()).collect();
    distribute(&mut cs, &precommits);
    for c in &cs { assert_eq!(c.finalized_height(), 1); }
}

#[test]
fn double_signing_proposer_stalls_then_recovers() {
    let kps = validators();
    let user = Keypair::dev("bft-user");
    let mut cs = chains(&kps);
    // Byzantine proposer v0 signs two different blocks at height 1:
    // A (empty) to nodes 0,1 and B (with a transfer) to nodes 2,3.
    let block_a = SignedBlock::sign(&kps[0], Block {
        height: 1, parent_hash: [0u8; 32], validator: kps[0].account(), txs: vec![] });
    let block_b = SignedBlock::sign(&kps[0], Block {
        height: 1, parent_hash: [0u8; 32], validator: kps[0].account(),
        txs: vec![SignedTx::sign(&user, 0, Tx::Transfer {
            from: user.account(), to: kps[1].account(),
            amount: AcuBalance::from_micro(777) })] });
    cs[0].accept_block(block_a.clone()).unwrap();
    cs[1].accept_block(block_a.clone()).unwrap();
    cs[2].accept_block(block_b.clone()).unwrap();
    cs[3].accept_block(block_b.clone()).unwrap();
    // Block double-sign evidence on the honest A-side node.
    assert_eq!(cs[1].accept_block(block_b.clone()), Err(TxError::DoubleSign));
    assert_eq!(cs[1].evidence.len(), 1);
    // Honest prevotes split 1 (A) vs 2 (B); Byzantine v0 prevotes both.
    let mut votes = vec![
        cs[1].cast_prevote_tip(&kps[1], 0).unwrap(),
        cs[2].cast_prevote_tip(&kps[2], 0).unwrap(),
        cs[3].cast_prevote_tip(&kps[3], 0).unwrap(),
        SignedVote::sign(&kps[0], VoteKind::Prevote, 1, 0, block_a.block.hash()),
        SignedVote::sign(&kps[0], VoteKind::Prevote, 1, 0, block_b.block.hash()),
    ];
    distribute(&mut cs, &votes);
    votes.clear();
    // Second Byzantine vote is equivocation evidence, not counted:
    // A tally 2, B tally 2, no polka, nothing finalized (safe stall).
    assert_eq!(cs[2].bft.equivocations.len(), 1);
    assert_eq!(cs[2].bft.equivocations[0].voter, kps[0].account());
    for c in &cs { assert_eq!(c.finalized_height(), 0); }
    assert_eq!(cs[2].cast_precommit_tip(&kps[2], 0), Err(BftError::NoPolka));
    // Recovery: B fork extends to height 2, A-side honest node syncs
    // the longer chain (nothing finalized/locked yet), then 3 honest
    // validators finalize height 2 (height 1 B is final as ancestor).
    let block_b2 = SignedBlock::sign(&kps[1], Block {
        height: 2, parent_hash: block_b.block.hash(),
        validator: kps[1].account(), txs: vec![] });
    cs[2].accept_block(block_b2.clone()).unwrap();
    cs[3].accept_block(block_b2.clone()).unwrap();
    assert!(cs[1].sync_from(&alloc(), vec![block_b.clone(), block_b2.clone()]).unwrap());
    assert_eq!(cs[1].state.balance(&kps[1].account()), 777);
    vote_round(&mut cs[1..4], &kps[1..4], &[0, 1, 2], 0);
    for c in &cs[1..4] {
        assert_eq!(c.finalized_height(), 2);
        assert_eq!(c.bft.finalized_hash, block_b2.block.hash());
    }
}

#[test]
fn checkpoint_blocks_reorg_and_foreign_cert_wins() {
    let kps = validators();
    let user = Keypair::dev("bft-user");
    let mut cs = chains(&kps);
    let sb = produce_all(&mut cs, &kps);
    vote_round(&mut cs, &kps, &[0, 1, 2], 0);
    assert_eq!(cs[0].finalized_height(), 1);
    let cert = cs[0].bft.checkpoint(1).unwrap().clone();
    // Lagging node that saw the block but no votes finalizes from cert.
    let mut lagging = Chain::genesis(
        kps.iter().map(|k| k.account()).collect(), &alloc());
    lagging.accept_block(sb.clone()).unwrap();
    assert_eq!(lagging.finalized_height(), 0);
    lagging.apply_checkpoint(&cert).unwrap();
    assert_eq!(lagging.finalized_height(), 1);
    // Longer conflicting fork cannot reorg past the checkpoint.
    let fork1 = SignedBlock::sign(&kps[0], Block {
        height: 1, parent_hash: [0u8; 32], validator: kps[0].account(),
        txs: vec![SignedTx::sign(&user, 0, Tx::Transfer {
            from: user.account(), to: kps[0].account(),
            amount: AcuBalance::from_micro(1) })] });
    let fork2 = SignedBlock::sign(&kps[1], Block {
        height: 2, parent_hash: fork1.block.hash(),
        validator: kps[1].account(), txs: vec![] });
    assert_eq!(cs[0].sync_from(&alloc(), vec![fork1.clone(), fork2.clone()]),
        Err(TxError::FinalityConflict));
    assert_eq!(cs[0].state.height, 1, "finalized chain untouched");
    // A 2-of-4 certificate is not a quorum.
    let weak = FinalityCheckpoint { height: 1, block_hash: fork1.block.hash(),
        precommits: [0usize, 1].iter().map(|&i| SignedVote::sign(
            &kps[i], VoteKind::Precommit, 1, 0, fork1.block.hash())).collect() };
    assert!(!weak.verify(&cs[0].validators));
    assert_eq!(cs[0].apply_checkpoint(&weak), Err(BftError::BadCheckpoint));
    // Even a full-quorum conflicting cert cannot replace the first
    // checkpoint (that would need >1/3 Byzantine; first finality wins).
    let conflicting = FinalityCheckpoint { height: 1,
        block_hash: fork1.block.hash(),
        precommits: [0usize, 1, 2].iter().map(|&i| SignedVote::sign(
            &kps[i], VoteKind::Precommit, 1, 0, fork1.block.hash())).collect() };
    assert!(conflicting.verify(&cs[0].validators));
    assert_eq!(cs[0].apply_checkpoint(&conflicting),
        Err(BftError::FinalityConflict));
    assert_eq!(cs[0].bft.finalized_hash, sb.block.hash());
    // Node stuck on the fork: applying the real cert finalizes the
    // foreign hash, blocks extending the fork, and sync adopts the
    // certified chain.
    let mut stuck = Chain::genesis(
        kps.iter().map(|k| k.account()).collect(), &alloc());
    stuck.accept_block(fork1.clone()).unwrap();
    stuck.apply_checkpoint(&cert).unwrap();
    assert_eq!(stuck.finalized_height(), 1);
    assert_eq!(stuck.accept_block(fork2), Err(TxError::FinalityConflict));
    let a2 = SignedBlock::sign(&kps[1], Block {
        height: 2, parent_hash: sb.block.hash(),
        validator: kps[1].account(), txs: vec![] });
    assert!(stuck.sync_from(&alloc(), vec![sb.clone(), a2]).unwrap());
    assert_eq!(stuck.state.height, 2);
    assert_eq!(stuck.finalized_height(), 1, "finality preserved across sync");
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("alkaid-bft-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn single_validator_node_still_finalizes() {
    // Production-compat: today's 1-validator set has quorum 1 and
    // finalizes its own tip (no safety gain until the set grows).
    let v = Keypair::dev("bft-solo");
    let dir = tmpdir("solo");
    let mut n = Node::open(dir, vec![v.account()], alloc(), Some(v)).unwrap();
    n.produce().unwrap();
    assert_eq!(n.chain.finalized_height(), 1);
    assert_eq!(n.take_outbox_votes().len(), 2, "prevote + precommit");
}

#[test]
fn four_node_tcp_gossip_finalizes_one_silent_and_restart() {
    let kps = validators();
    let set: Vec<_> = kps.iter().map(|k| k.account()).collect();
    let addrs: Vec<String> = (0..4).map(|i| format!("127.0.0.1:{}", 19201 + i)).collect();
    let dirs: Vec<PathBuf> = (0..4).map(|i| tmpdir(&format!("node{i}"))).collect();
    let nodes: Vec<Arc<Mutex<Node>>> = (0..4).map(|i| Arc::new(Mutex::new(
        Node::open(dirs[i].clone(), set.clone(), alloc(), Some(kps[i].clone())).unwrap()
    ))).collect();
    for (i, n) in nodes.iter().enumerate() {
        let n = n.clone();
        let addr = addrs[i].clone();
        std::thread::spawn(move || { let _ = serve_p2p(&addr, n); });
    }
    let rpc_node = nodes[0].clone();
    std::thread::spawn(move || { let _ = serve_rpc("127.0.0.1:19205", rpc_node); });
    std::thread::sleep(Duration::from_millis(300));

    // Mesh-gossip outbox votes among `live` nodes until all of them
    // finalize `height` (or deadline). Votes peers cast in reply to
    // a gossip are collected and redistributed, like main does.
    let mesh_until_final = |live: &[usize], height: u64, mut pending: Vec<SignedVote>| {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if live.iter().all(|&i| nodes[i].lock().unwrap().chain.finalized_height() >= height) {
                return;
            }
            assert!(Instant::now() < deadline, "finality timeout at height {height}");
            for &i in live {
                pending.extend(nodes[i].lock().unwrap().take_outbox_votes());
            }
            let mut batch = std::mem::take(&mut pending);
            batch.sort_by_key(|sv| (sv.vote.voter, sv.vote.height,
                sv.vote.round, sv.vote.kind as u8, sv.vote.block_hash));
            batch.dedup();
            for sv in &batch {
                for &j in live {
                    if kps[j].account() == sv.vote.voter { continue; }
                    if let Ok(replies) = gossip_vote(&addrs[j], sv) {
                        pending.extend(replies);
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    };

    // Height 1: proposer v0, block gossiped to all, votes mesh.
    let sb1 = nodes[0].lock().unwrap().produce().unwrap();
    let mut pending = Vec::new();
    for j in 1..4 { pending.extend(gossip_block(&addrs[j], &sb1).unwrap()); }
    mesh_until_final(&[0, 1, 2, 3], 1, pending);
    let hash1 = sb1.block.hash();
    for n in &nodes {
        assert_eq!(n.lock().unwrap().chain.bft.finalized_hash, hash1);
    }

    // Height 2: proposer v1; node 3 silent (no block, no votes).
    // Remaining 3 = quorum, so finality still advances.
    let sb2 = nodes[1].lock().unwrap().produce().unwrap();
    let mut pending = Vec::new();
    for j in [0usize, 2] { pending.extend(gossip_block(&addrs[j], &sb2).unwrap()); }
    mesh_until_final(&[0, 1, 2], 2, pending);
    assert_eq!(nodes[3].lock().unwrap().chain.finalized_height(), 1,
        "silent node lags, others finalized without it");

    // RPC exposes finality + checkpoint certificate.
    let fin = rpc_call("127.0.0.1:19205", "alkaid_finality", json!({})).unwrap();
    assert_eq!(fin["result"]["finalized_height"], json!(2), "{fin}");
    assert_eq!(fin["result"]["validators"], json!(4));
    assert_eq!(fin["result"]["quorum"], json!(3));
    let cp = rpc_call("127.0.0.1:19205", "alkaid_checkpoint",
        json!({ "height": 2 })).unwrap();
    assert_eq!(cp["result"]["found"], json!(true), "{cp}");
    assert!(cp["result"]["signers"].as_array().unwrap().len() >= 3);

    // Restart node 0 from disk: blocks.log + votes.log replay
    // restores finality without any peer help.
    let reopened = Node::open(dirs[0].clone(), set.clone(), alloc(),
        Some(kps[0].clone())).unwrap();
    assert_eq!(reopened.chain.state.height, 2);
    assert_eq!(reopened.chain.finalized_height(), 2);
    assert_eq!(reopened.chain.bft.finalized_hash, sb2.block.hash());
    assert!(reopened.chain.state.check_conservation());
}

#[test]
fn validator_set_rotation_restart_and_rollback() {
    // Production switch shape: 1 validator -> 4 validators on the
    // same data dir, produce under the new set, restart (must not
    // replay new-set blocks under the old snapshot set), then roll
    // back to the single validator and restart again.
    let kps = validators();
    let set4: Vec<_> = kps.iter().map(|k| k.account()).collect();
    let dir = tmpdir("rotate");
    {
        let mut n = Node::open(dir.clone(), vec![kps[0].account()],
            alloc(), Some(kps[0].clone())).unwrap();
        for _ in 0..3 { n.produce().unwrap(); }
        n.write_snapshot().unwrap();
        assert_eq!(n.chain.state.height, 3);
    }
    {
        // Rotate to 4: historical blocks replay under snapshot set.
        let mut n = Node::open(dir.clone(), set4.clone(),
            alloc(), Some(kps[1].clone())).unwrap();
        assert_eq!(n.chain.state.height, 3);
        assert_eq!(n.chain.validators.len(), 4);
        // Heights 4..=7 rotate through all four proposers; this node
        // (v1) produces its turn + fallback for the others via
        // produce_any (timing stagger is Node::produce's job).
        for _ in 0..4 { n.produce_any().unwrap(); }
        assert_eq!(n.chain.state.height, 7);
    }
    {
        // Restart under the 4-set: snapshot was persisted at rotation
        // time, so new-set blocks in blocks.log replay cleanly.
        let n = Node::open(dir.clone(), set4.clone(),
            alloc(), Some(kps[2].clone())).unwrap();
        assert_eq!(n.chain.state.height, 7);
        assert!(n.chain.state.check_conservation());
    }
    {
        // Rollback to single validator, produce, restart again.
        let mut n = Node::open(dir.clone(), vec![kps[0].account()],
            alloc(), Some(kps[0].clone())).unwrap();
        assert_eq!(n.chain.state.height, 7);
        n.produce().unwrap();
        assert_eq!(n.chain.state.height, 8);
        assert_eq!(n.chain.finalized_height(), 8, "quorum=1 finalizes");
    }
    let n = Node::open(dir, vec![kps[0].account()],
        alloc(), Some(kps[0].clone())).unwrap();
    assert_eq!(n.chain.state.height, 8);
}

#[test]
fn fallback_proposer_when_rotation_validator_offline() {
    // v0 is rotation proposer for height 1 but offline; v1 must be
    // able to produce after the fallback delay, and the block must
    // be accepted by the other live validators. Non-members never.
    std::env::set_var("ALKAID_FALLBACK_MS", "50");
    let kps = validators();
    let set: Vec<_> = kps.iter().map(|k| k.account()).collect();
    let dirs: Vec<PathBuf> = (0..4).map(|i| tmpdir(&format!("fb{i}"))).collect();
    let mut nodes: Vec<Node> = (0..4).map(|i|
        Node::open(dirs[i].clone(), set.clone(), alloc(),
            Some(kps[i].clone())).unwrap()).collect();
    // Immediately: not v1's turn and tip is fresh -> refused.
    assert!(nodes[1].produce().is_err());
    std::thread::sleep(Duration::from_millis(80));
    let sb = nodes[1].produce().unwrap();
    assert_eq!(sb.block.height, 1);
    assert_eq!(sb.block.validator, kps[1].account());
    for i in [2usize, 3] { nodes[i].accept(sb.clone()).unwrap(); }
    // Outsider block rejected even with a valid signature.
    let outsider = Keypair::dev("bft-outsider");
    let bad = SignedBlock::sign(&outsider, Block {
        height: 2, parent_hash: sb.block.hash(),
        validator: outsider.account(), txs: vec![] });
    assert_eq!(nodes[2].accept(bad), Err(TxError::NotValidator));
    std::env::remove_var("ALKAID_FALLBACK_MS");
}
