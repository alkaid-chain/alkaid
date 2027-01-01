"""SSRF guard for miner-announced endpoints (S-fix #8).

Endpoints announced by miners / a bootstrap directory are untrusted:
a client must never be steered at loopback, private, link-local
(incl. cloud metadata 169.254.169.254), multicast or reserved
addresses, and redirects must not cross hosts. User-configured
static peers are the operator's own choice and bypass this guard
at the call site; local dev can opt in with
CIN_ALLOW_PRIVATE_ENDPOINT=1.
"""
import ipaddress, os, socket
from urllib.parse import urlparse


def _is_public_ip(ip):
    a = ipaddress.ip_address(ip)
    return not (a.is_private or a.is_loopback or a.is_link_local
                or a.is_multicast or a.is_reserved
                or a.is_unspecified or getattr(a, 'is_site_local', False))


def validate_public_endpoint(url, resolve=True):
    """Return normalized url or raise ValueError."""
    if os.environ.get("CIN_ALLOW_PRIVATE_ENDPOINT") == "1":
        return url.rstrip("/") if isinstance(url, str) else url
    if not isinstance(url, str) or len(url) > 300:
        raise ValueError("endpoint must be an http(s) URL")
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("endpoint must be an http(s) URL")
    if u.username or u.password:
        raise ValueError("endpoint must not carry credentials")
    host = u.hostname.lower()
    if host in ("localhost",) or host.endswith(".local") \
            or host.endswith(".internal"):
        raise ValueError(f"endpoint host {host} is not public")
    # IP literal: check directly. Hostname: resolve and require
    # EVERY answer public (rebinding with a mixed answer set is
    # rejected; residual TOCTOU at connect time is bounded by the
    # redirect guard + short timeouts, stated plainly).
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal:
        if not _is_public_ip(host):
            raise ValueError(f"endpoint IP {host} is not public")
    elif resolve:
        try:
            infos = socket.getaddrinfo(host, u.port or
                                       (443 if u.scheme == "https"
                                        else 80),
                                       proto=socket.IPPROTO_TCP)
        except OSError as e:
            raise ValueError(f"endpoint host {host} unresolvable: {e}")
        ips = {i[4][0] for i in infos}
        if not ips or not all(_is_public_ip(i) for i in ips):
            raise ValueError(
                f"endpoint host {host} resolves non-public {sorted(ips)}")
    return url.rstrip("/")
