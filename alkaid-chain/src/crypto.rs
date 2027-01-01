//! Ed25519 keys: account id = public key bytes.
use crate::AccountId;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};

#[derive(Clone)]
pub struct Keypair(pub SigningKey);

impl Keypair {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Keypair(SigningKey::from_bytes(&seed))
    }
    /// Deterministic dev key from a label (tests/demo only).
    pub fn dev(label: &str) -> Self {
        Self::from_seed(sha256(label.as_bytes()))
    }
    pub fn account(&self) -> AccountId {
        self.0.verifying_key().to_bytes()
    }
    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        self.0.sign(msg).to_bytes()
    }
}

pub fn verify(account: &AccountId, msg: &[u8], sig: &[u8; 64]) -> bool {
    let Ok(vk) = VerifyingKey::from_bytes(account) else { return false };
    // S-fix #12: strict verification rejects small-order /
    // non-canonical public keys and malleable signatures.
    vk.verify_strict(msg, &Signature::from_bytes(sig)).is_ok()
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub fn from_hex(s: &str) -> Option<Vec<u8>> {
    // S-fix #2: byte-level parse. Slicing &s[i..i+2] panicked on
    // non-ASCII input (char boundary), and the panic while holding
    // the node Mutex poisoned it, bricking the node remotely.
    let b = s.as_bytes();
    if b.len() % 2 != 0 { return None; }
    let nib = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        out.push((nib(pair[0])? << 4) | nib(pair[1])?);
    }
    Some(out)
}
