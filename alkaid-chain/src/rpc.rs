//! JSON-RPC over HTTP (POST /) and raw TCP lines.
//! Methods: alkaid_height, alkaid_balance{account}, alkaid_nonce{account},
//! alkaid_block{height}, alkaid_submitTx{tx_hex}, alkaid_produceBlock,
//! alkaid_evidence. Accounts are 64-char hex (ed25519 pubkey).
use crate::codec::*;
use crate::crypto::{from_hex, to_hex};
use crate::node::SharedNode;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Per-IP token buckets, read vs write tiers. Env-tunable:
/// ALKAID_RPC_READ_BURST (120) / ALKAID_RPC_READ_PER_SEC (2)
/// ALKAID_RPC_WRITE_BURST (20) / ALKAID_RPC_WRITE_PER_SEC (0.5)
/// Write tier = submitTx/produceBlock/faucet. Body cap 64KB (existing).
#[derive(Clone)]
pub struct RateLimiter {
    buckets: Arc<Mutex<HashMap<(IpAddr, bool), (f64, Instant)>>>,
}
impl RateLimiter {
    pub fn new() -> Self { RateLimiter { buckets: Arc::new(Mutex::new(HashMap::new())) } }
    pub fn allow(&self, ip: IpAddr, write: bool) -> bool {
        let (burst, per_sec) = if write {
            (env_f64("ALKAID_RPC_WRITE_BURST", 20.0), env_f64("ALKAID_RPC_WRITE_PER_SEC", 0.5))
        } else {
            (env_f64("ALKAID_RPC_READ_BURST", 120.0), env_f64("ALKAID_RPC_READ_PER_SEC", 2.0))
        };
        let now = Instant::now();
        let mut map = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() > 10000 { map.retain(|_, (_, seen)| now.duration_since(*seen).as_secs() < 3600); }
        let entry = map.entry((ip, write)).or_insert((burst, now));
        let elapsed = now.duration_since(entry.1).as_secs_f64();
        entry.0 = (entry.0 + elapsed * per_sec).min(burst);
        entry.1 = now;
        if entry.0 >= 1.0 { entry.0 -= 1.0; true } else { false }
    }
}
fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
pub fn is_write_method(method: &str) -> bool {
    matches!(method, "alkaid_submitTx" | "alkaid_produceBlock" | "alkaid_faucet")
}

pub fn handle_rpc(node: &SharedNode, req: &Value) -> Value {
    let id = req.get("id").cloned().unwrap_or(json!(null));
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(json!({}));
    let result: Result<Value, String> = (|| {
        let mut n = node.lock().unwrap_or_else(|e| e.into_inner());
        Ok(match method {
            "alkaid_height" => json!({ "height": n.chain.state.height }),
            "alkaid_balance" => {
                let acct = parse_acct(&params)?;
                let bal = n.chain.state.balance(&acct).micro();
                let red = n.chain.state.redeemable_balance(&acct).micro();
                json!({ "balance": bal, "redeemable": red, "non_redeemable": bal - red,
                    "stake": n.chain.state.stake(&acct).micro(), "unit": "micro-ACU" })
            }
            "alkaid_bond" => {
                let cid = params.get("contract_id").and_then(|v| v.as_u64())
                    .ok_or("contract_id required")?;
                match n.chain.state.bonds.get(&cid) {
                    Some((miner, ben, amt, red, exp)) => json!({
                        "found": true, "contract_id": cid,
                        "miner": to_hex(miner), "beneficiary": to_hex(ben),
                        "amount_micro": amt.micro(),
                        "redeemable_micro": red.micro(),
                        "expiry_height": exp }),
                    None => json!({ "found": false, "contract_id": cid }),
                }
            }
            "alkaid_nonce" => {
                let acct = parse_acct(&params)?;
                json!({ "nonce": n.chain.state.nonce(&acct) })
            }
            "alkaid_block" => {
                let h = params.get("height").and_then(|v| v.as_u64()).ok_or("height required")?;
                match n.chain.blocks.iter().find(|b| b.block.height == h) {
                    Some(b) => json!({
                        "height": b.block.height,
                        "hash": to_hex(&b.block.hash()),
                        "parent_hash": to_hex(&b.block.parent_hash),
                        "validator": to_hex(&b.block.validator),
                        "tx_count": b.block.txs.len(),
                        "block_hex": to_hex(&encode_signed_block(b)),
                    }),
                    None => return Err("block not found".into()),
                }
            }
            "alkaid_submitTx" => {
                let hex = params.get("tx_hex").and_then(|v| v.as_str()).ok_or("tx_hex required")?;
                let stx = from_hex(hex).and_then(|b| decode_signed_tx(&b)).ok_or("bad tx encoding")?;
                n.submit_tx(stx).map_err(|e| format!("{e:?}"))?;
                json!({ "accepted": true, "mempool": n.mempool.len() })
            }
            "alkaid_produceBlock" => {
                // Public-node guard: block production is timer-driven;
                // manual produce only when operator explicitly enables.
                if std::env::var("ALKAID_ALLOW_PRODUCE").as_deref() != Ok("1") {
                    return Err("produceBlock disabled on public node".into());
                }
                let sb = n.produce().map_err(|e| format!("{e:?}"))?;
                json!({ "height": sb.block.height, "hash": to_hex(&sb.block.hash()) })
            }
            "alkaid_faucet" => {
                // Faucet permanently disabled (2026-12-27): free ACU
                // could be farmed with bulk accounts. Miners earn ACU
                // by inference; users buy ACU on the sell-order market.
                return Err("faucet disabled: no free ACU; miners earn ACU by inference, users buy ACU".into());
            }
            "alkaid_stats" => {
                let st = &n.chain.state;
                let mut recent = Vec::new();
                for b in n.chain.blocks.iter().rev() {
                    for stx in b.block.txs.iter().rev() {
                        if let crate::Tx::SettleInference { task_id, miner, payment, .. } = &stx.tx {
                            recent.push(json!({ "height": b.block.height, "task_id": task_id,
                                "miner": to_hex(miner), "payment_micro": payment.micro() }));
                            if recent.len() >= 10 { break; }
                        }
                    }
                    if recent.len() >= 10 { break; }
                }
                json!({ "height": st.height, "models": st.models.len(),
                    "miners": st.miners.len(), "total_issued_micro": st.total_issued.micro(),
                    "total_workload_micro": st.total_workload.micro(),
                    "settled_tasks": st.settled_tasks.len(),
                    "open_orders": st.sell_orders.len(),
                    "recent_settlements": recent, "unit": "micro-ACU" })
            }
            "alkaid_orders" => {
                // Order book, cheapest first. price_micro_per_acu =
                // micro quote-units per ACU; quote unit is agreed
                // off-chain, there is no official reference price.
                let mut orders: Vec<Value> = n.chain.state.sell_orders.iter()
                    .map(|(id, (seller, amt, _red, price))| json!({
                        "order_id": id, "seller": to_hex(seller),
                        "amount_micro": amt.micro(),
                        "price_micro_per_acu": price,
                        "total_quote_micro": (*price as i128
                            * amt.micro() as i128 / 1_000_000) as i64 }))
                    .collect();
                orders.sort_by_key(|o| o["price_micro_per_acu"].as_i64().unwrap_or(i64::MAX));
                let floor = n.chain.state.sell_orders.values().map(|o| o.3).min();
                json!({ "orders": orders,
                    "floor_price_micro_per_acu": floor,
                    "quote": "micro quote-units per ACU; unit agreed off-chain, no official anchor" })
            }
            "alkaid_trades" => {
                // Filled-trade price history, newest first.
                let limit = params.get("limit").and_then(|v| v.as_u64())
                    .unwrap_or(50).min(1000) as usize;
                let trades: Vec<Value> = n.chain.state.trade_history.iter().rev()
                    .take(limit)
                    .map(|(oid, seller, buyer, amt, price, h)| json!({
                        "order_id": oid, "seller": to_hex(seller),
                        "buyer": to_hex(buyer), "amount_micro": amt.micro(),
                        "price_micro_per_acu": price, "height": h }))
                    .collect();
                let last = n.chain.state.trade_history.last().map(|t| t.4);
                json!({ "trades": trades,
                    "last_price_micro_per_acu": last,
                    "quote": "micro quote-units per ACU; unit agreed off-chain, no official anchor" })
            }
            "alkaid_miners" => json!({ "miners": n.chain.state.miners.iter()
                .map(|(a, t)| json!({ "account": to_hex(a), "gpu_tier": t,
                    "stake": n.chain.state.stake(a).micro() })).collect::<Vec<_>>() }),
            "alkaid_models" => json!({ "models": n.chain.state.models.iter()
                .map(|((id, ver), m)| json!({ "model_id": id, "version": ver,
                    "total_params": m.total_params,
                    "moe_active_permille": m.moe_active_permille,
                    "attn_flops_per_token": m.attn_flops_per_token,
                    "precision_tier": m.precision_tier,
                    "weights_hash": to_hex(&m.weights_hash) })).collect::<Vec<_>>() }),
            "alkaid_evidence" => json!({
                "double_sign": n.chain.evidence.iter().map(|(v, h, a, b)| json!({
                    "validator": to_hex(v), "height": h,
                    "hash_a": to_hex(a), "hash_b": to_hex(b),
                })).collect::<Vec<_>>(),
                "vote_equivocation": n.chain.bft.equivocations.iter().map(|e| json!({
                    "validator": to_hex(&e.voter),
                    "kind": format!("{:?}", e.kind),
                    "height": e.height, "round": e.round,
                    "hash_a": to_hex(&e.hash_a), "hash_b": to_hex(&e.hash_b),
                })).collect::<Vec<_>>()
            }),
            "alkaid_finality" => json!({
                "height": n.chain.state.height,
                "finalized_height": n.chain.bft.finalized_height,
                "finalized_hash": to_hex(&n.chain.bft.finalized_hash),
                "validators": n.chain.bft.validators.len(),
                "quorum": n.chain.bft.quorum(),
            }),
            "alkaid_checkpoint" => {
                let h = params.get("height").and_then(|v| v.as_u64())
                    .unwrap_or(n.chain.bft.finalized_height);
                match n.chain.bft.checkpoint(h) {
                    Some(cp) => json!({
                        "found": true, "height": cp.height,
                        "hash": to_hex(&cp.block_hash),
                        "signers": cp.precommits.iter()
                            .map(|sv| to_hex(&sv.vote.voter)).collect::<Vec<_>>(),
                        "checkpoint_hex": to_hex(&cp.encode()),
                    }),
                    None => json!({ "found": false, "height": h }),
                }
            }
            _ => return Err("unknown method".into()),
        })
    })();
    match result {
        Ok(r) => json!({ "jsonrpc": "2.0", "id": id, "result": r }),
        Err(e) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": e } }),
    }
}

fn parse_acct(params: &Value) -> Result<crate::AccountId, String> {
    let hex = params.get("account").and_then(|v| v.as_str()).ok_or("account required")?;
    let bytes = from_hex(hex).ok_or("bad account hex")?;
    bytes.try_into().map_err(|_| "account must be 32 bytes".to_string())
}

pub fn serve_rpc(addr: &str, node: SharedNode) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let limiter = RateLimiter::new();
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        if let Ok(mut s) = stream {
            if active.load(Ordering::Relaxed) >= 64 { continue; }
            let peer_ip = s.peer_addr().map(|a| a.ip())
                .unwrap_or(IpAddr::from([0, 0, 0, 0]));
            let n = node.clone();
            let limiter = limiter.clone();
            let active = active.clone();
            active.fetch_add(1, Ordering::Relaxed);
            std::thread::spawn(move || {
                let _guard = scopeguard(active);
                // S-fix #4: read/write timeouts (Slowloris slots
                // must expire, not pin all 64 connections).
                let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(match s.try_clone() { Ok(x) => x, Err(_) => return });
                let mut first = String::new();
                if reader.by_ref().take(65537).read_line(&mut first).is_err() { return; }
                if first.len() > 65536 { return; } // raw TCP line cap
                let is_post = first.starts_with("POST");
                if first.starts_with("OPTIONS") {
                    // drain headers, answer CORS preflight (public read RPC)
                    let mut total = 0usize;
                    loop { let mut h = String::new();
                        if reader.by_ref().take(8193).read_line(&mut h).is_err()
                            || h.len() > 8192 { return; }
                        total += h.len();
                        if total > 16384 { return; }
                        if h.trim().is_empty() { break; } }
                    let _ = write!(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: POST\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\n\r\n");
                    return;
                }
                let body: String = if is_post {
                    // minimal HTTP: headers until blank, then Content-Length body
                    let mut len = 0usize;
                    let mut total = 0usize;
                    loop {
                        let mut h = String::new();
                        // S-fix #4: per-line + total header caps.
                        if reader.by_ref().take(8193).read_line(&mut h).is_err()
                            || h.len() > 8192 { return; }
                        total += h.len();
                        if total > 16384 { return; }
                        if h.trim().is_empty() { break; }
                        if let Some(v) = h.to_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    if len > 65536 { return; } // public RPC body cap
                    let mut buf = vec![0u8; len];
                    if reader.read_exact(&mut buf).is_err() { return; }
                    String::from_utf8_lossy(&buf).into_owned()
                } else {
                    first
                };
                let req: Value = serde_json::from_str(body.trim()).unwrap_or(json!({}));
                let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
                if !limiter.allow(peer_ip, is_write_method(method)) {
                    let resp = json!({"jsonrpc":"2.0","id":req.get("id").cloned().unwrap_or(json!(null)),
                        "error":{"code":-32005,"message":"rate limited"}}).to_string();
                    if is_post {
                        let _ = write!(s, "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\n\r\n{}", resp.len(), resp);
                    } else {
                        let _ = writeln!(s, "{resp}");
                    }
                    return;
                }
                let resp = handle_rpc(&n, &req).to_string();
                if is_post {
                    // Single assembled write_all + graceful FIN: forwarding
                        // layers intermittently truncated multi-fragment writes
                        // under concurrency (2027-01-01 public-port repro).
                        let out = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}", resp.len(), resp);
                        let _ = s.write_all(out.as_bytes());
                        let _ = s.shutdown(std::net::Shutdown::Write);
                } else {
                    let _ = writeln!(s, "{resp}");
                }
            });
        }
    }
    Ok(())
}

/// Client helper: one JSON-RPC call over raw TCP.
pub fn rpc_call(addr: &str, method: &str, params: Value) -> std::io::Result<Value> {
    let mut s = std::net::TcpStream::connect(addr)?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
    let req = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    writeln!(s, "{req}")?;
    let mut reader = BufReader::new(s);
    let mut line = String::new();
    reader.by_ref().take(1_048_577).read_line(&mut line)?;
    if line.len() > 1_048_576 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData, "rpc reply too large"));
    }
    Ok(serde_json::from_str(&line).unwrap_or(json!(null)))
}


struct ConnGuard(Arc<AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) { self.0.fetch_sub(1, Ordering::Relaxed); }
}
fn scopeguard(active: Arc<AtomicUsize>) -> ConnGuard { ConnGuard(active) }

#[cfg(test)]
mod rate_tests {
    use super::*;
    #[test]
    fn token_bucket_limits_burst() {
        std::env::set_var("ALKAID_RPC_WRITE_BURST", "3");
        std::env::set_var("ALKAID_RPC_WRITE_PER_SEC", "0");
        let rl = RateLimiter::new();
        let ip = IpAddr::from([127, 0, 0, 1]);
        assert!(rl.allow(ip, true));
        assert!(rl.allow(ip, true));
        assert!(rl.allow(ip, true));
        assert!(!rl.allow(ip, true), "4th write in burst must be limited");
        assert!(rl.allow(ip, false), "read tier is separate");
        assert!(is_write_method("alkaid_submitTx"));
        assert!(!is_write_method("alkaid_height"));
    }
}
