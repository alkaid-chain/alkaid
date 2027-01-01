use alkaid_chain::crypto::{to_hex, Keypair};
use alkaid_chain::node::{gossip_block, gossip_vote, serve_p2p, sync_with_peer, Node};
use alkaid_chain::rpc::serve_rpc;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Usage:
///   alkaid-chain demo
///   alkaid-chain node --data DIR (--seed LABEL | --seed-file PATH)
///                     --validators entry1,entry2,...
///                     --p2p 127.0.0.1:9101 --rpc 127.0.0.1:9102
///                     [--peer ADDR ...] [--fund LABEL:AMOUNT ...]
/// A validator entry is either a dev label (key = sha256(label)) or a
/// 64-hex account id (public key) — use hex entries for real
/// validators so no seed material appears in other nodes' configs.
/// --seed-file reads this node's seed from a file (64-hex = raw
/// 32-byte seed, anything else = dev label); keep it mode 600.
/// --peer may repeat: blocks/votes are mesh-gossiped to every peer
/// (full mesh among validators is what makes BFT finality live).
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

fn args_all(args: &[String], name: &str) -> Vec<String> {
    args.windows(2).filter(|w| w[0] == name).map(|w| w[1].clone()).collect()
}

static DEV_KEY_USED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
fn note_dev_key(what: &str) {
    DEV_KEY_USED.store(true, std::sync::atomic::Ordering::Relaxed);
    eprintln!("warning: dev key in use ({what}); refused on \
               non-loopback/production binds");
}

/// 64-hex entry = raw account id; anything else = dev label.
/// S-fix #12: a 64-char entry that is not valid hex is a typo'd
/// account id, NOT a dev label -- fail loudly instead of silently
/// deriving a known key.
fn parse_validator(entry: &str) -> alkaid_chain::AccountId {
    let e = entry.trim();
    if e.len() == 64 {
        let b = alkaid_chain::crypto::from_hex(e)
            .unwrap_or_else(|| panic!(
                "validator entry is 64 chars but not hex: {e}"));
        return <[u8; 32]>::try_from(b.as_slice()).unwrap();
    }
    note_dev_key("validator label");
    Keypair::dev(e).account()
}

fn load_keypair(args: &[String]) -> Keypair {
    if let Some(path) = arg(args, "--seed-file") {
        let content = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read seed file {path}: {e}"));
        let s = content.trim();
        if s.len() == 64 {
            let b = alkaid_chain::crypto::from_hex(s)
                .unwrap_or_else(|| panic!(
                    "seed file is 64 chars but not hex"));
            let seed = <[u8; 32]>::try_from(b.as_slice()).unwrap();
            return Keypair::from_seed(seed);
        }
        note_dev_key("seed-file label");
        return Keypair::dev(s);
    }
    note_dev_key("--seed label");
    Keypair::dev(&arg(args, "--seed").unwrap_or_else(|| "validator-1".into()))
}

fn run_node(args: &[String]) {
    let data = PathBuf::from(arg(args, "--data").unwrap_or_else(|| "alkaid-data".into()));
    let kp = load_keypair(args);
    let validators: Vec<_> = match arg(args, "--validators") {
        Some(list) => list.split(',').map(parse_validator).collect(),
        None => vec![kp.account()],
    };
    let mut allocations = Vec::new();
    for w in args.windows(2) {
        if w[0] == "--fund" {
            if let Some((label, amt)) = w[1].split_once(':') {
                note_dev_key("--fund label");
                allocations.push((Keypair::dev(label).account(), alkaid_chain::AcuBalance::from_micro(amt.parse().unwrap_or(0))));
            }
        }
    }
    // S-fix #12: dev keys (known to anyone) are refused when the
    // node would be reachable beyond loopback, or in production
    // mode, unless the operator explicitly overrides.
    let non_loopback = ["--rpc", "--p2p"].iter()
        .filter_map(|f| arg(args, f))
        .any(|a| !(a.starts_with("127.") || a.starts_with("localhost")
                   || a.starts_with("[::1]") || a.starts_with("unix:")));
    let production = non_loopback
        || std::env::var("ALKAID_PRODUCTION").as_deref() == Ok("1");
    if production
        && DEV_KEY_USED.load(std::sync::atomic::Ordering::Relaxed)
        && std::env::var("ALKAID_ALLOW_DEV_KEYS").as_deref() != Ok("1") {
        panic!("dev keys refused on non-loopback/production node; \
                use --seed-file with a 64-hex seed and hex \
                --validators (or ALKAID_ALLOW_DEV_KEYS=1)");
    }
    let node = Node::open(data, validators, allocations, Some(kp.clone()))
        .expect("open node");
    println!("摇光 Alkaid node account={} height={}",
        to_hex(&kp.account()), node.chain.state.height);
    let shared = Arc::new(Mutex::new(node));
    let peers = args_all(args, "--peer");
    // RPC listens BEFORE peer sync, and sync runs in the background:
    // a lagging restart must never leave the node unreachable while
    // it catches up (prod 2027-01-01: startup sync deadlocked and
    // RPC never listened). The stale-tip loop below also re-syncs.
    if let Some(rpc) = arg(args, "--rpc") {
        let n = shared.clone();
        std::thread::spawn(move || { let _ = serve_rpc(&rpc, n); });
        println!("rpc listening");
    }
    {
        let n = shared.clone();
        let sync_peers = peers.clone();
        std::thread::spawn(move || {
            for peer in &sync_peers {
                match sync_with_peer(peer, &n) {
                    Ok(()) => println!("synced with {peer}, height={}",
                        n.lock().unwrap_or_else(|e| e.into_inner())
                            .chain.state.height),
                    Err(e) => eprintln!("peer sync failed {peer}: {e}"),
                }
            }
        });
    }
    if let Some(ms) = arg(args, "--block-ms") {
        // FLOP-style 1s blocks: validator produces on its rotation
        // turn (or as staggered fallback if the proposer is offline).
        // Blocks and BFT votes are mesh-gossiped to every --peer;
        // replies (votes peers cast in response) are fed locally and
        // forwarded, bounded rounds, so prevote->polka->precommit->
        // quorum completes within one interval on a full mesh.
        // A stale tip also triggers peer sync (rejoin catch-up) and
        // a BFT round timeout (re-prevote in a higher round).
        let n = shared.clone();
        let interval: u64 = ms.parse().unwrap_or(1000);
        std::thread::spawn(move || {
            let mut last_height = 0u64;
            let mut height_since = std::time::Instant::now();
            let mut last_sync = std::time::Instant::now();
            loop {
                // Fine tick so tip-age pacing lands on the interval
                // regardless of tick phase across validators.
                std::thread::sleep(std::time::Duration::from_millis(interval.min(100)));
                let (block, mut pending, height, finalized) = {
                    let mut node = n.lock().unwrap_or_else(|e| e.into_inner());
                    // Pace to one block per interval across the set:
                    // only produce once the tip is at least one
                    // interval old (genesis height 0 exempt).
                    let block = if node.chain.state.height == 0
                        || node.tip_age() >= std::time::Duration::from_millis(interval) {
                        node.produce().ok()
                    } else { None };
                    let pending = node.take_outbox_votes();
                    (block, pending, node.chain.state.height,
                     node.chain.finalized_height())
                };
                if height != last_height {
                    last_height = height;
                    height_since = std::time::Instant::now();
                }
                let stale_for = height_since.elapsed();
                if stale_for > std::time::Duration::from_millis((interval * 5).max(3000))
                    && last_sync.elapsed() > std::time::Duration::from_millis(2000)
                    && !peers.is_empty() {
                    last_sync = std::time::Instant::now();
                    for peer in &peers { let _ = sync_with_peer(peer, &n); }
                    let mut node = n.lock().unwrap_or_else(|e| e.into_inner());
                    if node.chain.finalized_height() < node.chain.state.height {
                        node.bft_timeout();
                    }
                    pending.extend(node.take_outbox_votes());
                }
                let _ = finalized;
                if peers.is_empty() { continue; }
                if let Some(sb) = &block {
                    for peer in &peers {
                        if let Ok(replies) = gossip_block(peer, sb) {
                            pending.extend(replies);
                        }
                    }
                }
                // Feed everything we received into our own node first
                // (may trigger our precommit), then forward the whole
                // deduplicated set to every peer; collect replies and
                // repeat until nothing new (bounded).
                let mut seen: std::collections::BTreeSet<(alkaid_chain::AccountId, u64, u64, u8, [u8; 32])>
                    = std::collections::BTreeSet::new();
                for _ in 0..8 {
                    let mut batch = Vec::new();
                    for sv in pending.drain(..) {
                        let k = (sv.vote.voter, sv.vote.height, sv.vote.round,
                                 sv.vote.kind as u8, sv.vote.block_hash);
                        if seen.insert(k) { batch.push(sv); }
                    }
                    {
                        let mut node = n.lock().unwrap_or_else(|e| e.into_inner());
                        for sv in &batch { let _ = node.add_vote(sv.clone()); }
                        pending.extend(node.take_outbox_votes());
                    }
                    if batch.is_empty() && pending.is_empty() { break; }
                    for sv in &batch {
                        for peer in &peers {
                            if let Ok(replies) = gossip_vote(peer, sv) {
                                pending.extend(replies);
                            }
                        }
                    }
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
