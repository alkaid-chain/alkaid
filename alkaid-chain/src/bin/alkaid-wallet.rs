//! Standalone wallet binary; same CLI as `alkaid-chain wallet ...`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(alkaid_chain::wallet::run(&args));
}
