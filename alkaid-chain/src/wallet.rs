//! alkaid-wallet CLI: keygen / balance / nonce / transfer /
//! register-miner / escrow / settle / orders / trades / sell-order /
//! cancel-order. Signs txs locally, submits via
//! JSON-RPC `alkaid_submitTx`, waits for the signer's nonce to advance
//! (block inclusion proof) before reporting success.
//!
//! Key file format: one line of 64 hex chars = ed25519 seed.
//! `--seed-label LABEL` derives a dev key (sha256(label)); testnet only,
//! never for value. Real miners must use `keygen`.

use crate::codec::encode_signed_tx;
use crate::crypto::{from_hex, to_hex, Keypair};
use crate::{AccountId, AcuBalance, SignedTx, Tx};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub const DEFAULT_RPC: &str = "http://rpc.generalintelligence.top:25748/";

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}
fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}
fn req(args: &[String], name: &str) -> Result<String, String> {
    arg(args, name).ok_or_else(|| format!("missing {name}"))
}
fn req_i64(args: &[String], name: &str) -> Result<i64, String> {
    req(args, name)?.parse().map_err(|_| format!("{name} must be an integer"))
}
fn req_u64(args: &[String], name: &str) -> Result<u64, String> {
    req(args, name)?.parse().map_err(|_| format!("{name} must be an integer"))
}

fn parse_account(hex: &str) -> Result<AccountId, String> {
    let b = from_hex(hex.trim()).ok_or("bad account hex")?;
    b.try_into().map_err(|_| "account must be 32 bytes (64 hex chars)".to_string())
}

/// Load keypair from --key FILE (hex seed) or --seed-label LABEL (dev only).
fn load_key(args: &[String]) -> Result<Keypair, String> {
    if let Some(label) = arg(args, "--seed-label") {
        eprintln!("warning: --seed-label is a public dev key, testnet only");
        return Ok(Keypair::dev(&label));
    }
    let path = req(args, "--key")?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let seed_hex = text.lines().map(|l| l.trim())
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .ok_or("key file empty")?;
    let seed = from_hex(seed_hex).ok_or("key file: seed must be hex")?;
    let seed: [u8; 32] = seed.try_into().map_err(|_| "seed must be 32 bytes")?;
    Ok(Keypair::from_seed(seed))
}

/// One JSON-RPC call. `rpc` may be http://host:port[/path] or host:port
/// (raw TCP line protocol, as the node also accepts).
pub fn rpc_http(rpc: &str, method: &str, params: Value) -> Result<Value, String> {
    let req = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    let body = req.to_string();
    let (hostport, path, http) = if let Some(rest) = rpc.strip_prefix("http://") {
        match rest.find('/') {
            Some(i) => (rest[..i].to_string(), rest[i..].to_string(), true),
            None => (rest.to_string(), "/".to_string(), true),
        }
    } else if rpc.starts_with("https://") {
        return Err("https RPC not supported by wallet (no TLS deps); use http endpoint".into());
    } else {
        (rpc.to_string(), "/".to_string(), false)
    };
    // Honor http_proxy/HTTP_PROXY (absolute-URI form) for proxied networks;
    // direct connection otherwise. Localhost never proxied.
    let proxy = if http && !hostport.starts_with("127.0.0.1") && !hostport.starts_with("localhost") {
        std::env::var("http_proxy").or_else(|_| std::env::var("HTTP_PROXY")).ok()
            .and_then(|p| parse_proxy(&p))
    } else { None };
    let connect_to = proxy.as_ref().map(|(hp, _)| hp.clone()).unwrap_or_else(|| hostport.clone());
    let mut s = TcpStream::connect(&connect_to).map_err(|e| format!("connect {connect_to}: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(15))).ok();
    if http {
        let host = hostport.split(':').next().unwrap_or(&hostport);
        let (target, auth) = match &proxy {
            Some((_, auth)) => (format!("http://{hostport}{path}"),
                auth.as_ref().map(|a| format!("Proxy-Authorization: Basic {a}\r\n")).unwrap_or_default()),
            None => (path.clone(), String::new()),
        };
        write!(s, "POST {target} HTTP/1.1\r\nHost: {host}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(), body).map_err(|e| e.to_string())?;
    } else {
        writeln!(s, "{body}").map_err(|e| e.to_string())?;
    }
    let mut resp = String::new();
    s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let json_part = if http {
        resp.split("\r\n\r\n").nth(1).unwrap_or("").trim()
    } else {
        resp.trim()
    };
    let v: Value = serde_json::from_str(json_part)
        .map_err(|e| format!("bad RPC response ({e}): {}", &resp[..resp.len().min(200)]))?;
    if let Some(err) = v.get("error") {
        return Err(format!("RPC error: {}", err["message"].as_str().unwrap_or("unknown")));
    }
    Ok(v["result"].clone())
}

/// Parse http://[user:pass@]host:port -> (hostport, Option<base64(user:pass)>)
fn parse_proxy(p: &str) -> Option<(String, Option<String>)> {
    let rest = p.strip_prefix("http://")?;
    let rest = rest.trim_end_matches('/');
    match rest.rsplit_once('@') {
        Some((userinfo, hostport)) => Some((hostport.to_string(), Some(base64(userinfo.as_bytes())))),
        None => Some((rest.to_string(), None)),
    }
}

fn base64(data: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = c.len();
        let v = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | (*c.get(2).unwrap_or(&0) as u32);
        out.push(T[(v >> 18) as usize & 63] as char);
        out.push(T[(v >> 12) as usize & 63] as char);
        out.push(if n > 1 { T[(v >> 6) as usize & 63] as char } else { '=' });
        out.push(if n > 2 { T[v as usize & 63] as char } else { '=' });
    }
    out
}

fn get_nonce(rpc: &str, acct: &AccountId) -> Result<u64, String> {
    let r = rpc_http(rpc, "alkaid_nonce", json!({ "account": to_hex(acct) }))?;
    r["nonce"].as_u64().ok_or_else(|| "no nonce in response".into())
}

/// Sign, submit, and wait until signer nonce advances (tx included).
fn submit_and_wait(rpc: &str, kp: &Keypair, tx: Tx) -> Result<Value, String> {
    let nonce = get_nonce(rpc, &kp.account())?;
    let height = rpc_http(rpc, "alkaid_height", json!({}))?["height"]
        .as_u64().unwrap_or(0);
    let stx = SignedTx::sign_with_expiry(kp, nonce, tx, height + 600);
    let r = rpc_http(rpc, "alkaid_submitTx",
        json!({ "tx_hex": to_hex(&encode_signed_tx(&stx)) }))?;
    println!("submitted nonce={nonce} mempool={}", r["mempool"]);
    for _ in 0..60 {
        std::thread::sleep(Duration::from_millis(500));
        if get_nonce(rpc, &kp.account())? > nonce {
            let h = rpc_http(rpc, "alkaid_height", json!({}))?;
            println!("confirmed at height={}", h["height"]);
            return Ok(h);
        }
    }
    Err("tx not confirmed within 30s (check nonce/balance; tx may have been rejected at block time)".into())
}

fn cmd_keygen(args: &[String]) -> Result<(), String> {
    let out = req(args, "--out")?;
    if std::path::Path::new(&out).exists() && !flag(args, "--force") {
        return Err(format!("{out} exists (use --force to overwrite)"));
    }
    let mut seed = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom").map_err(|e| e.to_string())?;
    f.read_exact(&mut seed).map_err(|e| e.to_string())?;
    let kp = Keypair::from_seed(seed);
    std::fs::write(&out, format!("{}\n", to_hex(&seed))).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;
    }
    println!("key file: {out} (keep secret, never share)");
    println!("account:  {}", to_hex(&kp.account()));
    Ok(())
}

fn resolve_account(args: &[String]) -> Result<AccountId, String> {
    if let Some(a) = arg(args, "--account") {
        parse_account(&a)
    } else {
        Ok(load_key(args)?.account())
    }
}

const USAGE: &str = "\
alkaid-wallet — 摇光 Alkaid 钱包 CLI
usage:
  alkaid-wallet keygen --out FILE [--force]
  alkaid-wallet account --key FILE
  alkaid-wallet balance [--rpc URL] (--account HEX | --key FILE)
  alkaid-wallet nonce   [--rpc URL] (--account HEX | --key FILE)
  alkaid-wallet transfer       [--rpc URL] --key FILE --to HEX --amount-micro N
  alkaid-wallet register-miner [--rpc URL] --key FILE [--stake-micro N] [--gpu-tier N]
                               (stake optional: spot tier starts at 0, earnings auto-top-up)
  alkaid-wallet escrow         [--rpc URL] --key FILE --task-id N --amount-micro N [--deadline-blocks N]
  alkaid-wallet lock-bond      [--rpc URL] --key FILE --contract-id N --beneficiary HEX --amount-micro N [--expiry-blocks N]
  alkaid-wallet release-bond   [--rpc URL] --key FILE --contract-id N
  alkaid-wallet orders         [--rpc URL]   (sell-order book, price_micro_per_acu)
  alkaid-wallet trades         [--rpc URL]   (filled-trade price history)
  alkaid-wallet sell-order     [--rpc URL] --key FILE --order-id N --amount-micro N
                               --price-micro-per-acu N  (quote unit agreed off-chain)
  alkaid-wallet cancel-order   [--rpc URL] --key FILE --order-id N
  alkaid-wallet settle         [--rpc URL] --key FILE --task-id N --miner HEX
                               --model-id N --model-version N
                               --in-tokens N --out-tokens N --payment-micro N [--rep N]
amounts are micro-ACU (1 ACU = 1,000,000 micro). --seed-label LABEL may
replace --key for public dev keys (testnet only, never for value).";

pub fn run(args: &[String]) -> i32 {
    let rpc = arg(args, "--rpc").unwrap_or_else(|| DEFAULT_RPC.into());
    // allow --rpc before the subcommand too
    let mut cleaned: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--rpc" && cleaned.is_empty() { i += 2; continue; }
        cleaned.push(args[i].clone());
        i += 1;
    }
    let args = &cleaned[..];
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };
    let result: Result<(), String> = (|| {
        match cmd {
            "keygen" => cmd_keygen(rest),
            "account" => {
                println!("{}", to_hex(&load_key(rest)?.account()));
                Ok(())
            }
            "balance" => {
                let acct = resolve_account(rest)?;
                let r = rpc_http(&rpc, "alkaid_balance", json!({ "account": to_hex(&acct) }))?;
                println!("account:        {}", to_hex(&acct));
                println!("balance:        {} micro-ACU", r["balance"]);
                println!("redeemable:     {} micro-ACU (可赎回来源)", r["redeemable"]);
                println!("non_redeemable: {} micro-ACU (不可兑)", r["non_redeemable"]);
                println!("stake:          {} micro-ACU", r["stake"]);
                Ok(())
            }
            "nonce" => {
                let acct = resolve_account(rest)?;
                println!("{}", get_nonce(&rpc, &acct)?);
                Ok(())
            }
            "transfer" => {
                let kp = load_key(rest)?;
                let to = parse_account(&req(rest, "--to")?)?;
                let amount = req_i64(rest, "--amount-micro")?;
                submit_and_wait(&rpc, &kp, Tx::Transfer {
                    from: kp.account(), to, amount: AcuBalance::from_micro(amount) })?;
                Ok(())
            }
            "register-miner" => {
                let kp = load_key(rest)?;
                let stake: i64 = arg(rest, "--stake-micro")
                    .map(|v| v.parse()).transpose()
                    .map_err(|_| "--stake-micro must be an integer")?.unwrap_or(0);
                let tier: u64 = arg(rest, "--gpu-tier").map(|v| v.parse())
                    .transpose().map_err(|_| "--gpu-tier must be an integer")?.unwrap_or(1);
                submit_and_wait(&rpc, &kp, Tx::RegisterMiner {
                    who: kp.account(), stake_amount: AcuBalance::from_micro(stake),
                    gpu_tier: tier })?;
                println!("miner registered: {}", to_hex(&kp.account()));
                Ok(())
            }
            "escrow" => {
                let kp = load_key(rest)?;
                let height = rpc_http(&rpc, "alkaid_height", json!({}))?["height"]
                    .as_u64().unwrap_or(0);
                let dl: u64 = arg(rest, "--deadline-blocks")
                    .map(|v| v.parse()).transpose()
                    .map_err(|_| "--deadline-blocks must be an integer")?
                    .unwrap_or(600);
                submit_and_wait(&rpc, &kp, Tx::EscrowTask {
                    task_id: req_u64(rest, "--task-id")?, payer: kp.account(),
                    amount: AcuBalance::from_micro(req_i64(rest, "--amount-micro")?),
                    deadline_height: height + dl })?;
                Ok(())
            }
            "lock-bond" => {
                let kp = load_key(rest)?;
                let height = rpc_http(&rpc, "alkaid_height", json!({}))?["height"]
                    .as_u64().unwrap_or(0);
                let exp: u64 = arg(rest, "--expiry-blocks")
                    .map(|v| v.parse()).transpose()
                    .map_err(|_| "--expiry-blocks must be an integer")?
                    .unwrap_or(100_000);
                submit_and_wait(&rpc, &kp, Tx::LockBond {
                    contract_id: req_u64(rest, "--contract-id")?,
                    miner: kp.account(),
                    beneficiary: parse_account(&req(rest, "--beneficiary")?)?,
                    amount: AcuBalance::from_micro(req_i64(rest, "--amount-micro")?),
                    expiry_height: height + exp })?;
                println!("bond locked");
                Ok(())
            }
            "release-bond" => {
                let kp = load_key(rest)?;
                submit_and_wait(&rpc, &kp, Tx::ReleaseBond {
                    contract_id: req_u64(rest, "--contract-id")?,
                    caller: kp.account() })?;
                Ok(())
            }
            "orders" => {
                let r = rpc_http(&rpc, "alkaid_orders", json!({}))?;
                println!("floor_price_micro_per_acu: {}", r["floor_price_micro_per_acu"]);
                if let Some(orders) = r["orders"].as_array() {
                    if orders.is_empty() { println!("(no open sell orders)"); }
                    for o in orders {
                        println!("order {} seller {} amount {} micro-ACU price {} micro-quote/ACU total {} micro-quote",
                            o["order_id"], o["seller"].as_str().unwrap_or(""),
                            o["amount_micro"], o["price_micro_per_acu"],
                            o["total_quote_micro"]);
                    }
                }
                println!("quote unit is agreed off-chain with the seller; no official anchor. Pay off-chain, validator fills after confirmation.");
                Ok(())
            }
            "trades" => {
                let r = rpc_http(&rpc, "alkaid_trades", json!({ "limit": 50 }))?;
                println!("last_price_micro_per_acu: {}", r["last_price_micro_per_acu"]);
                if let Some(trades) = r["trades"].as_array() {
                    if trades.is_empty() { println!("(no filled trades yet)"); }
                    for t in trades {
                        println!("height {} order {} amount {} micro-ACU price {} micro-quote/ACU",
                            t["height"], t["order_id"], t["amount_micro"],
                            t["price_micro_per_acu"]);
                    }
                }
                Ok(())
            }
            "sell-order" => {
                let kp = load_key(rest)?;
                submit_and_wait(&rpc, &kp, Tx::PlaceSellOrder {
                    order_id: req_u64(rest, "--order-id")?,
                    seller: kp.account(),
                    amount: AcuBalance::from_micro(req_i64(rest, "--amount-micro")?),
                    price_micro: req_i64(rest, "--price-micro-per-acu")?,
                })?;
                println!("sell order placed (only redeemable-source ACU can be listed)");
                Ok(())
            }
            "cancel-order" => {
                let kp = load_key(rest)?;
                submit_and_wait(&rpc, &kp, Tx::CancelSellOrder {
                    order_id: req_u64(rest, "--order-id")?,
                    seller: kp.account(),
                })?;
                println!("sell order cancelled, escrow refunded");
                Ok(())
            }
            "settle" => {
                let kp = load_key(rest)?;
                let rep: i64 = arg(rest, "--rep").map(|v| v.parse())
                    .transpose().map_err(|_| "--rep must be an integer")?.unwrap_or(950);
                submit_and_wait(&rpc, &kp, Tx::SettleInference {
                    task_id: req_u64(rest, "--task-id")?,
                    payer: kp.account(),
                    miner: parse_account(&req(rest, "--miner")?)?,
                    model_match: true,
                    miner_rep_permille: rep,
                    model_id: req_u64(rest, "--model-id")?,
                    model_version: req_u64(rest, "--model-version")?,
                    in_tokens: req_i64(rest, "--in-tokens")?,
                    out_tokens: req_i64(rest, "--out-tokens")?,
                    verified: true,
                    quality_permille: 1000,
                    delivery_permille: 1000,
                    payment: AcuBalance::from_micro(req_i64(rest, "--payment-micro")?),
                })?;
                Ok(())
            }
            _ => Err(USAGE.into()),
        }
    })();
    match result {
        Ok(()) => 0,
        Err(e) => { eprintln!("error: {e}"); 1 }
    }
}
