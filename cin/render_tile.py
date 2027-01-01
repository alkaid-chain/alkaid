"""Deterministic integer tile renderer — Alkaid render tenant prototype.

Spec (all integer, no float anywhere in the render path):
  - Fixed point scale S = 2^16. Scene coordinates are integers in units of 1/S.
  - Orthographic camera looking down -z. Pixel (px, py) of a W x H frame maps to
    world x = (2*px - W) * S // W * VIEW, y = (H - 2*py) * S // H * VIEW
    with VIEW = 2 (world half-extent). Integer division truncates toward zero
    via int() on the exact rational — defined here, same on every machine.
  - Spheres: center (cx, cy, cz), radius r, albedo (r8, g8, b8), all integers.
    Ray-sphere: dx = x-cx, dy = y-cy, d2 = dx*dx + dy*dy; hit iff d2 < r*r.
    z_surface = cz + isqrt(r*r - d2). Nearest (largest z) sphere wins;
    ties broken by lower sphere index (strict > comparison).
  - Shading: normal nz = isqrt(r*r-d2) * S // r  (z component, fixed point).
    Light direction fixed (0, 0, 1) plus ambient 1/4:
    shade = S//4 + (3*S//4) * nz // S   in [S/4, S]
    channel = albedo * shade // S, clamped to [0, 255].
  - Background: vertical gradient, channel = 16 + 32*py//H (blue-ish tint
    via per-channel offsets), pure integer.

Because every operation is integer add/mul/isqrt/floor-div, the output bytes
are bit-identical on any hardware, any thread count, any tile split. That is
the whole point: a tile is a verifiable work unit. Miners render disjoint
row-tiles; each tile commits to a hash chain
  H_i = sha256(H_{i-1} || scene_hash || tile_index || tile_bytes)
and an auditor spot-recomputes a tile and compares bytes/hash. Flipping one
pixel breaks the hash — no tolerance, same as the shard-inference audit.
"""
import hashlib
import math

S = 1 << 16
VIEW = 2

# Default scene: three spheres, integer fixed-point coordinates.
DEFAULT_SCENE = (
    # cx, cy, cz, radius, (r, g, b)
    (-S // 2, -S // 4, 0, S * 3 // 4, (220, 80, 60)),
    (S // 2, S // 4, -S // 2, S // 2, (60, 180, 90)),
    (0, S // 2, -S, S * 5 // 8, (70, 110, 230)),
)


def scene_hash(scene=DEFAULT_SCENE):
    h = hashlib.sha256()
    for cx, cy, cz, r, (cr, cg, cb) in scene:
        h.update(f"{cx},{cy},{cz},{r},{cr},{cg},{cb};".encode())
    return h.digest()


def _pixel(px, py, w, h, scene):
    # world coords, truncation toward zero on exact rationals
    x = _trunc_div((2 * px - w) * S * VIEW, w)
    y = _trunc_div((h - 2 * py) * S * VIEW, h)
    best_z = None
    best = None
    for idx, (cx, cy, cz, r, albedo) in enumerate(scene):
        dx = x - cx
        dy = y - cy
        d2 = dx * dx + dy * dy
        r2 = r * r
        if d2 >= r2:
            continue
        dz = math.isqrt(r2 - d2)
        z = cz + dz
        if best_z is None or z > best_z:  # strict: lower index wins ties
            best_z = z
            nz = dz * S // r
            shade = S // 4 + (3 * S // 4) * nz // S
            best = tuple(min(255, c * shade // S) for c in albedo)
    if best is not None:
        return best
    g = 16 + 32 * py // h
    return (g // 2, g // 2, g)


def _trunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def render_rows(y0, y1, w=96, h=96, scene=DEFAULT_SCENE):
    """Render rows [y0, y1) -> bytes of RGB triples, row-major."""
    out = bytearray()
    for py in range(y0, y1):
        for px in range(w):
            out.extend(_pixel(px, py, w, h, scene))
    return bytes(out)


def split_tiles(h, n_miners):
    """Row ranges per miner, as even as possible, deterministic."""
    base, rem = divmod(h, n_miners)
    tiles, y = [], 0
    for i in range(n_miners):
        rows = base + (1 if i < rem else 0)
        tiles.append((y, y + rows))
        y += rows
    return tiles


def tile_commit(prev_hash, scene_h, tile_index, tile_bytes):
    return hashlib.sha256(
        prev_hash + scene_h + tile_index.to_bytes(4, "big") + tile_bytes
    ).digest()


def render_frame_tiled(w=96, h=96, n_miners=3, scene=DEFAULT_SCENE):
    """Returns (frame_bytes, chain_head, [(y0,y1,tile_bytes,tile_hash), ...])."""
    scene_h = scene_hash(scene)
    prev = b"\x00" * 32
    frame = bytearray()
    tiles = []
    for i, (y0, y1) in enumerate(split_tiles(h, n_miners)):
        tb = render_rows(y0, y1, w, h, scene)
        th = tile_commit(prev, scene_h, i, tb)
        tiles.append((y0, y1, tb, th))
        frame.extend(tb)
        prev = th
    return bytes(frame), prev, tiles


def audit_tile(y0, y1, claimed_bytes, w=96, h=96, scene=DEFAULT_SCENE):
    """Spot-recompute one tile; True iff byte-identical."""
    return render_rows(y0, y1, w, h, scene) == claimed_bytes


if __name__ == "__main__":
    frame, head, tiles = render_frame_tiled()
    frame1, head1, _ = render_frame_tiled(n_miners=1)
    print(f"frame {len(frame)} bytes, 3-miner chain head {head.hex()[:16]}…")
    print(f"tile-split invariant: {frame == frame1}")
    print(f"audit tile0 honest: {audit_tile(*tiles[0][:2], tiles[0][2])}")
    bad = bytearray(tiles[1][2]); bad[0] ^= 1
    print(f"audit tile1 1-bit cheat detected: {not audit_tile(*tiles[1][:2], bytes(bad))}")
