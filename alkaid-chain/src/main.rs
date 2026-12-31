use alkaid_chain::crypto::{to_hex, Keypair};
use alkaid_chain::node::{gossip_block, gossip_vote, serve_p2p, sync_with_peer, Node};
use alkaid_chain::rpc::serve_rpc;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Usage:
///   alkaid-chain demo
///   alkaid-chain node --data DIR --seed LABEL --validators label1,label2
///                     --p2p 127.0.0.1:9101 --rpc 127.0.0.1:9102 [--peer ADDR]
///                     [--fund LABEL:AMOUNT ...]
/// Dev keys are derived from labels (demo/testnet only, not for value).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("wallet") => std::process::exit(alkaid_chain::wallet::run(&args[2..])),
        Some("node") => run_node(&args[2..]),
        Some("register-models") => register_models(&args[2..]),
        Some("models") => print_models(),
        _ => demo(),
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn run_node(args: &[String]) {
    let data = PathBuf::from(arg(args, "--data").unwrap_or_else(|| "alkaid-data".into()));
    let seed = arg(args, "--seed").unwrap_or_else(|| "validator-1".into());
    let kp = Keypair::dev(&seed);
    let validators: Vec<_> = arg(args, "--validators")
        .unwrap_or_else(|| seed.clone())
        .split(',').map(|l| Keypair::dev(l.trim()).account()).collect();
    let mut allocations = Vec::new();
    for w in args.windows(2) {
        if w[0] == "--fund" {
            if let Some((label, amt)) = w[1].split_once(':') {
                allocations.push((Keypair::dev(label).account(), alkaid_chain::AcuBalance::from_micro(amt.parse().unwrap_or(0))));
            }
        }
    }
    let node = Node::open(data, validators, allocations, Some(kp.clone()))
        .expect("open node");
    println!("摇光 Alkaid node account={} height={}",
        to_hex(&kp.account()), node.chain.state.height);
    let shared = Arc::new(Mutex::new(node));
    if let Some(peer) = arg(args, "--peer") {
        match sync_with_peer(&peer, &shared) {
            Ok(()) => println!("synced with {peer}, height={}",
                shared.lock().unwrap().chain.state.height),
            Err(e) => eprintln!("peer sync failed: {e}"),
        }
    }
    if let Some(rpc) = arg(args, "--rpc") {
        let n = shared.clone();
        std::thread::spawn(move || { let _ = serve_rpc(&rpc, n); });
        println!("rpc listening");
    }
    if let Some(ms) = arg(args, "--block-ms") {
        // FLOP-style 1s blocks: validator produces on interval when due.
        // Produced blocks and BFT votes (prevote/precommit outbox) are
        // gossiped to --peer when given; without a peer, peers pull via
        // HELLO/GETBLOCKS sync as before.
        let n = shared.clone();
        let peer = arg(args, "--peer");
        let interval: u64 = ms.parse().unwrap_or(1000);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(interval));
            let (block, votes) = {
                let mut node = n.lock().unwrap();
                let block = node.produce().ok(); // NotValidator when not our turn
                (block, node.take_outbox_votes())
            };
            if let Some(peer) = &peer {
                // Gossip block + votes; peers reply with votes they
                // cast in response. Feed replies into our node and
                // forward any votes that triggers (bounded rounds).
                let mut pending = votes;
                if let Some(sb) = &block {
                    if let Ok(replies) = gossip_block(peer, sb) {
                        pending.extend(replies);
                    }
                }
                for _ in 0..8 {
                    if pending.is_empty() { break; }
                    let mut replies = Vec::new();
                    for sv in &pending {
                        if let Ok(r) = gossip_vote(peer, sv) { replies.extend(r); }
                    }
                    let mut node = n.lock().unwrap();
                    for sv in replies { let _ = node.add_vote(sv); }
                    pending = node.take_outbox_votes();
                }
            }
        });
        println!("block production every {interval}ms");
    }
    let p2p = arg(args, "--p2p").unwrap_or_else(|| "127.0.0.1:9101".into());
    println!("p2p listening on {p2p}");
    serve_p2p(&p2p, shared).expect("p2p serve");
}

fn demo() {
    use alkaid_chain::{Chain, SignedTx, Tx};
    println!("摇光 Alkaid L1 — VUC 可验证有效计算，奖励成果而非消耗");
    let validator = Keypair::dev("validator-1");
    let user = Keypair::dev("user-1");
    let miner = Keypair::dev("miner-1");
    let mut chain = Chain::genesis(
        vec![validator.account()],
        &[(user.account(), alkaid_chain::AcuBalance::from_micro(100_000_000)), (miner.account(), alkaid_chain::AcuBalance::from_micro(10_000_000))],
    );
    chain.produce_signed_block(&validator, vec![
        SignedTx::sign(&validator, 0, Tx::RegisterModel { model_id: 1,
            params: alkaid_chain::vuc::ModelRef { version: 1,
                total_params: 7_000_000_000, moe_active_permille: 1000,
                attn_flops_per_token: 0, precision_tier: 1, weights_hash: [7; 32] } }),
        SignedTx::sign(&miner, 0, Tx::Stake { who: miner.account(), amount: alkaid_chain::AcuBalance::from_micro(5_000_000) }),
    ]).unwrap();
    let sb = chain.produce_signed_block(&validator, vec![
        SignedTx::sign(&user, 0, Tx::EscrowTask { task_id: 1, payer: user.account(), amount: alkaid_chain::AcuBalance::from_micro(8192), deadline_height: 0 }),
        SignedTx::sign(&user, 1, Tx::SettleInference {
            task_id: 1, payer: user.account(), miner: miner.account(),
            model_match: true, miner_rep_permille: 950,
            model_id: 1, model_version: 1, in_tokens: 0, out_tokens: 1000,
            verified: true, quality_permille: 1000, delivery_permille: 1000,
            payment: alkaid_chain::AcuBalance::from_micro(8192),
        }),
    ]).unwrap();
    println!("block #{} hash={}", sb.block.height, to_hex(&sb.block.hash()));
    println!("VUC metered={} micro-ACU workload (0.000014 ACU reference work)", chain.state.total_workload);
    println!("user balance={} miner balance={} burned={} conservation={}",
        chain.state.balance(&user.account()),
        chain.state.balance(&miner.account()),
        chain.state.total_burned,
        chain.state.check_conservation());
}

fn print_models() {
    for c in alkaid_chain::models::CATALOG {
        println!("{}\t{}\t{}\ttotal={} active_permille={} tier={} microACU/Mtok={}\t{}",
            c.id, c.name, c.family, c.total_params, c.active_permille,
            c.precision_tier, c.micro_acu_per_mtok(), c.note);
    }
}

/// 把目录里全部模型以 RegisterModel 交易注册到指定 RPC 节点。
/// 已注册的 (id,version) 跳过（幂等）。签名用 dev 种子（测试网）。
fn register_models(args: &[String]) {
    use alkaid_chain::codec::encode_signed_tx;
    use alkaid_chain::rpc::rpc_call;
    use alkaid_chain::{SignedTx, Tx};
    let rpc = arg(args, "--rpc").unwrap_or_else(|| "127.0.0.1:9102".into());
    let seed = arg(args, "--seed").unwrap_or_else(|| "model-registrar".into());
    let kp = Keypair::dev(&seed);
    let existing = rpc_call(&rpc, "alkaid_models", serde_json::json!({}))
        .expect("alkaid_models");
    let have: Vec<u64> = existing["result"]["models"].as_array()
        .map(|a| a.iter().filter_map(|m| m["model_id"].as_u64()).collect())
        .unwrap_or_default();
    let nonce_resp = rpc_call(&rpc, "alkaid_nonce",
        serde_json::json!({ "account": to_hex(&kp.account()) })).expect("nonce");
    let mut nonce = nonce_resp["result"]["nonce"].as_u64().unwrap_or(0);
    let mut sent = 0;
    for c in alkaid_chain::models::CATALOG {
        if have.contains(&c.id) { println!("skip {} (already registered)", c.name); continue; }
        let stx = SignedTx::sign(&kp, nonce, Tx::RegisterModel {
            model_id: c.id, params: c.model_ref() });
        let r = rpc_call(&rpc, "alkaid_submitTx",
            serde_json::json!({ "tx_hex": to_hex(&encode_signed_tx(&stx)) }))
            .expect("submitTx");
        println!("register {} id={} -> {}", c.name, c.id, r);
        nonce += 1; sent += 1;
    }
    println!("sent {sent} RegisterModel txs");
}
