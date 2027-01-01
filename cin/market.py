"""ACU buy-side market: order book / trade history publication and a
pluggable off-chain payment-channel interface.

Red lines (enforced here, not just documented):
- No payment is collected by this code and no payment provider is
  bound. The only built-in channel is `none` (disabled). Fiat/USDT
  providers plug in behind `PaymentChannel` later, after an explicit
  operator decision; until then every channel reports not-configured.
- Nothing here marks ACU redeemable, fills a sell order, or moves
  funds. A buy intent only validates the order and returns payment
  instructions; the validator fills on-chain (FillSellOrder) after
  the off-chain payment is manually confirmed with the seller.
- ACU has no official price anchor: prices are whatever sellers ask
  (price_micro_per_acu = micro quote-units per ACU, quote unit agreed
  off-chain between buyer and seller) and whatever trades filled at.
"""
import os, re, time
from dataclasses import dataclass, field

QUOTE_NOTE = ("micro quote-units per ACU; quote unit agreed off-chain "
              "between buyer and seller, no official anchor")
_ACCOUNT_RE = re.compile(r"^[0-9a-fA-F]{64}$")


# --- order book / trade normalization (legacy RPC compat) -------------
def _price_micro(entry):
    """Current field, or legacy milli field scaled x1000 to micro.
    The legacy key is read only here, at the gateway boundary, so old
    nodes still publish a correct book during rollout/rollback."""
    if entry.get("price_micro_per_acu") is not None:
        return int(entry["price_micro_per_acu"])
    legacy = entry.get("price_energy_milli_per_acu")
    if legacy is not None:
        return int(legacy) * 1000
    return None


def normalize_orderbook(raw):
    orders = []
    for o in (raw or {}).get("orders", []):
        price = _price_micro(o)
        amount = int(o.get("amount_micro", 0))
        orders.append({
            "order_id": o.get("order_id"),
            "seller": o.get("seller"),
            "amount_micro": amount,
            "price_micro_per_acu": price,
            "total_quote_micro": (price * amount // 1_000_000
                                  if price is not None else None),
        })
    orders.sort(key=lambda o: (o["price_micro_per_acu"] is None,
                               o["price_micro_per_acu"] or 0))
    floor = orders[0]["price_micro_per_acu"] if orders else None
    return {"orders": orders, "floor_price_micro_per_acu": floor,
            "quote": QUOTE_NOTE}


def normalize_trades(raw):
    trades = []
    for t in (raw or {}).get("trades", []):
        trades.append({
            "order_id": t.get("order_id"), "seller": t.get("seller"),
            "buyer": t.get("buyer"),
            "amount_micro": int(t.get("amount_micro", 0)),
            "price_micro_per_acu": _price_micro(t),
            "height": t.get("height"),
        })
    last = trades[0]["price_micro_per_acu"] if trades else None
    return {"trades": trades, "last_price_micro_per_acu": last,
            "quote": QUOTE_NOTE}


# --- pluggable payment channels (interface only) ----------------------
@dataclass
class Invoice:
    """What a real provider would return. `pay_to`/`instructions` are
    provider-issued; this codebase never invents them."""
    channel: str
    order_id: int
    amount_quote_micro: int
    quote_unit: str
    pay_to: str = ""
    instructions: str = ""
    expires_at: float = 0.0
    provider_ref: str = ""


@dataclass
class PaymentStatus:
    channel: str
    provider_ref: str
    state: str  # unpaid | paid | expired | unknown | not_configured
    detail: str = ""


class PaymentChannel:
    """Interface a fiat/USDT provider implements to plug in.

    Contract for implementers:
    - create_invoice() must not move ACU; it only asks the provider
      for payment instructions for `amount_quote_micro` quote-units.
    - verify_payment() reports provider-side settlement only. Even a
      `paid` result never fills the order by itself: the operator
      confirms and the validator submits FillSellOrder on-chain.
    - No channel may mark ACU redeemable or promise a price anchor.
    Secrets come from the operator's env, never from this repo.
    """
    name = "abstract"
    quote_unit = ""
    configured = False

    def create_invoice(self, order, buyer_account):
        raise NotImplementedError

    def verify_payment(self, provider_ref):
        raise NotImplementedError

    def public_info(self):
        return {"channel": self.name, "quote_unit": self.quote_unit,
                "configured": self.configured,
                "collects_payment": False}


class DisabledChannel(PaymentChannel):
    """Built-in placeholder: clearly labelled, collects nothing."""
    name = "none"
    quote_unit = ""
    configured = False

    def create_invoice(self, order, buyer_account):
        return Invoice(channel=self.name, order_id=order["order_id"],
                       amount_quote_micro=order["total_quote_micro"],
                       quote_unit="agreed-with-seller",
                       instructions=("No fiat/USDT payment channel is "
                                     "connected yet. Agree the quote "
                                     "unit and payment method directly "
                                     "with the seller off-chain; the "
                                     "validator fills the order after "
                                     "manual confirmation."),
                       expires_at=time.time() + 3600)

    def verify_payment(self, provider_ref):
        return PaymentStatus(channel=self.name, provider_ref=provider_ref,
                             state="not_configured",
                             detail="no payment channel connected; "
                                    "confirmation is manual")

    def public_info(self):
        info = super().public_info()
        info["note"] = ("interface reserved for a future fiat/USDT "
                        "provider; not connected, collects nothing")
        return info


def channels_from_env(env=None):
    """Registry from ALKAID_PAYMENT_CHANNELS (comma list). Only the
    disabled placeholder ships; naming a real provider here without
    an implementation stays disabled and says so, never silently
    pretends to collect."""
    env = os.environ if env is None else env
    names = [n.strip() for n in
             env.get("ALKAID_PAYMENT_CHANNELS", "none").split(",")
             if n.strip()]
    out = []
    for name in names:
        if name == "none":
            out.append(DisabledChannel())
        else:
            ch = DisabledChannel()
            ch.name = name
            out.append(ch)
    return out or [DisabledChannel()]


def channels_public(env=None):
    return {"channels": [c.public_info() for c in channels_from_env(env)],
            "note": ("ACU price comes from sell orders/trades only; "
                     "no official anchor, no guaranteed redemption")}


# --- buy intent (validation + instructions, no side effects) ----------
def buy_intent(orderbook, order_id, buyer_account, channel_name="none",
               env=None):
    """Returns (http_status, payload). Pure: reads the normalized
    order book, never submits a tx, never marks anything redeemable."""
    if not isinstance(order_id, int) or order_id < 0:
        return 400, {"error": "order_id must be a non-negative integer"}
    if not _ACCOUNT_RE.match(buyer_account or ""):
        return 400, {"error": "buyer_account must be 64 hex chars "
                              "(ed25519 pubkey; generate with "
                              "alkaid-wallet keygen)"}
    order = next((o for o in orderbook["orders"]
                  if o["order_id"] == order_id), None)
    if order is None:
        return 404, {"error": "order not found (filled, cancelled, "
                              "or never placed); refresh the order book"}
    if (buyer_account.lower() == (order["seller"] or "").lower()):
        return 400, {"error": "buyer_account is the seller of this order"}
    channel = next((c for c in channels_from_env(env)
                    if c.name == channel_name), None)
    if channel is None:
        return 400, {"error": f"unknown payment channel {channel_name!r}",
                     **channels_public(env)}
    invoice = channel.create_invoice(order, buyer_account.lower())
    return 200, {
        "ok": True,
        "status": "awaiting_offchain_payment_confirmation",
        "order": order,
        "buyer_account": buyer_account.lower(),
        "channel": channel.public_info(),
        "invoice": {
            "amount_quote_micro": invoice.amount_quote_micro,
            "quote_unit": invoice.quote_unit,
            "pay_to": invoice.pay_to,
            "instructions": invoice.instructions,
            "expires_at": invoice.expires_at,
        },
        "next_steps": [
            "Agree the quote unit and pay the seller off-chain "
            "(no channel here collects payment yet).",
            "Send the operator the order_id, buyer_account and "
            "payment proof for manual confirmation.",
            "After confirmation the validator fills the order "
            "on-chain (FillSellOrder); the escrowed ACU lands in "
            "buyer_account. Check with alkaid-wallet balance.",
        ],
        "note": ("This intent does not reserve the order, move funds, "
                 "or mark ACU redeemable. First confirmed payment "
                 "fills; unconfirmed intents expire."),
    }
