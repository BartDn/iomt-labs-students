"""A tensor on the link as int8 with scale and zero point; little-endian, 10 + 4 ndim bytes of header:

    magic   4 bytes  b'IOMT'
    ndim    1 byte
    shape   ndim * 4 bytes, uint32
    scale   4 bytes, float32
    zero    1 byte, int8
    data    prod(shape) bytes, int8
"""
from __future__ import annotations

import struct

import numpy as np

__all__ = ["pack_int8", "unpack_int8"]

_MAGIC = b"IOMT"


def pack_int8(t) -> bytes:
    """t as int8 bytes (asymmetric, one scale per tensor; a constant tensor: scale 1, zero 0)."""
    a = np.asarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t,
                   dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi == lo:
        scale, zero = 1.0, 0
        q = np.zeros(a.shape, dtype=np.int8)
    else:
        scale = (hi - lo) / 255.0
        # lo → -128
        zero = int(np.clip(round(-128 - lo / scale), -128, 127))
        q = np.clip(np.round(a / scale) + zero, -128, 127).astype(np.int8)
    head = _MAGIC + struct.pack("<B", a.ndim)
    head += b"".join(struct.pack("<I", d) for d in a.shape)
    head += struct.pack("<fb", scale, zero)
    return head + q.tobytes()


def unpack_int8(b: bytes) -> np.ndarray:
    """Inverse of pack_int8: float32 array."""
    if b[:4] != _MAGIC:
        raise ValueError("manca l'intestazione IOMT: non è un payload di pack_int8")
    i = 4
    ndim = struct.unpack_from("<B", b, i)[0]
    i += 1
    shape = []
    for _ in range(ndim):
        shape.append(struct.unpack_from("<I", b, i)[0])
        i += 4
    scale, zero = struct.unpack_from("<fb", b, i)
    i += 5
    n = int(np.prod(shape)) if shape else 1
    q = np.frombuffer(b, dtype=np.int8, count=n, offset=i)
    if len(q) != n:
        raise ValueError(f"payload troncato: {len(q)} valori su {n} attesi")
    return ((q.astype(np.float32) - zero) * scale).reshape(shape)
