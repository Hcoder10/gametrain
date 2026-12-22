"""Reads blocks out of real Minecraft world files (Anvil region files, format of 1.18 and later)."""
from __future__ import annotations

import gzip
import struct
import zlib
from pathlib import Path

import numpy as np

from .data import AIR, McData


# ---------------------------------------------------------------------------------------------- NBT (big-endian)
def _nbt(buf: bytes):
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)
        pos += struct.calcsize(fmt)
        return v[0]

    def string():
        nonlocal pos
        n = rd(">H")
        s = buf[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def payload(t):
        nonlocal pos
        if t == 1: return rd(">b")
        if t == 2: return rd(">h")
        if t == 3: return rd(">i")
        if t == 4: return rd(">q")
        if t == 5: return rd(">f")
        if t == 6: return rd(">d")
        if t == 7:
            n = rd(">i"); v = buf[pos:pos + n]; pos += n; return v
        if t == 8: return string()
        if t == 9:
            et, n = rd(">b"), rd(">i")
            return [payload(et) for _ in range(n)]
        if t == 10:
            out = {}
            while True:
                tt = rd(">b")
                if tt == 0:
                    return out
                name = string()
                out[name] = payload(tt)
        if t == 11:
            n = rd(">i"); v = np.frombuffer(buf, ">i4", n, pos); pos += 4 * n; return v
        if t == 12:
            n = rd(">i"); v = np.frombuffer(buf, ">u8", n, pos); pos += 8 * n; return v
        raise ValueError(f"bad NBT tag {t}")

    t = rd(">b")
    string()
    return payload(t)


# ---------------------------------------------------------------------------------------------- region files
class World:
    """One dimension of a saved world. `region_dir` holds the r.X.Z.mca files."""

    def __init__(self, region_dir: str | Path, data: McData):
        self.dir, self.data = Path(region_dir), data
        self._chunks: dict[tuple[int, int], dict | None] = {}
        self._palette_cache: dict[tuple, int] = {}

    def _chunk(self, cx: int, cz: int) -> dict | None:
        key = (cx, cz)
        if key not in self._chunks:
            self._chunks[key] = self._read_chunk(cx, cz)
        return self._chunks[key]

    def _read_chunk(self, cx: int, cz: int) -> dict | None:
        f = self.dir / f"r.{cx >> 5}.{cz >> 5}.mca"
        if not f.exists():
            return None
        with open(f, "rb") as fh:
            fh.seek(4 * ((cx & 31) + (cz & 31) * 32))
            loc = struct.unpack(">I", fh.read(4))[0]
            off, count = loc >> 8, loc & 0xFF
            if off == 0 or count == 0:
                return None
            fh.seek(off * 4096)
            length, comp = struct.unpack(">IB", fh.read(5))
            raw = fh.read(length - 1)
        if comp == 2:
            raw = zlib.decompress(raw)
        elif comp == 1:
            raw = gzip.decompress(raw)
        elif comp != 3:
            raise ValueError(f"chunk compression {comp} not supported")
        nbt = _nbt(raw)
        if nbt.get("Status", "minecraft:full") not in ("minecraft:full", "full"):
            return None
        sections = {}
        for s in nbt.get("sections", []):
            bs = s.get("block_states")
            if not bs:
                continue
            ids = np.array([self._state(p) for p in bs["palette"]], dtype=np.int32)
            if "data" not in bs or len(ids) == 1:
                sections[s["Y"]] = np.full(4096, ids[0], dtype=np.int32)
                continue
            bits = max(4, int(np.ceil(np.log2(len(ids)))))
            per = 64 // bits  # entries never span two longs
            longs = np.asarray(bs["data"], dtype=np.uint64)
            shifts = (np.arange(per, dtype=np.uint64) * np.uint64(bits))
            idx = ((longs[:, None] >> shifts[None, :]) & np.uint64((1 << bits) - 1)).reshape(-1)[:4096]
            sections[s["Y"]] = ids[idx.astype(np.int64)]
        return sections

    def _state(self, entry: dict) -> int:
        props = entry.get("Properties") or {}
        key = (entry["Name"], tuple(sorted(props.items())))
        if key not in self._palette_cache:
            try:
                self._palette_cache[key] = self.data.state_id(entry["Name"], props)
            except (KeyError, ValueError):
                self._palette_cache[key] = AIR  # a block this data version does not know
        return self._palette_cache[key]

    def patch(self, x0: int, y0: int, z0: int, sx: int, sy: int, sz: int) -> np.ndarray:
        """Block state ids of the box starting at (x0, y0, z0), shape (sx, sy, sz), indexed [x, y, z]."""
        out = np.zeros((sx, sy, sz), dtype=np.int32)
        for cx in range(x0 >> 4, ((x0 + sx - 1) >> 4) + 1):
            for cz in range(z0 >> 4, ((z0 + sz - 1) >> 4) + 1):
                ch = self._chunk(cx, cz)
                if not ch:
                    continue
                for sec_y, blocks in ch.items():
                    by0 = sec_y * 16
                    ya, yb = max(y0, by0), min(y0 + sy, by0 + 16)
                    xa, xb = max(x0, cx * 16), min(x0 + sx, cx * 16 + 16)
                    za, zb = max(z0, cz * 16), min(z0 + sz, cz * 16 + 16)
                    if ya >= yb or xa >= xb or za >= zb:
                        continue
                    cube = blocks.reshape(16, 16, 16)  # [y, z, x]
                    sub = cube[ya - by0:yb - by0, za - cz * 16:zb - cz * 16, xa - cx * 16:xb - cx * 16]
                    out[xa - x0:xb - x0, ya - y0:yb - y0, za - z0:zb - z0] = sub.transpose(2, 0, 1)
        return out

    def surface_y(self, x: int, z: int, lo: int = -64, hi: int = 320) -> int:
        """Height of the highest block with a collision shape in column (x, z); `lo - 1` if none."""
        col = self.patch(x, lo, z, 1, hi - lo, 1)[0, :, 0]
        for y in range(len(col) - 1, -1, -1):
            if col[y] and self.data.boxes(int(col[y])):
                return lo + y
        return lo - 1
