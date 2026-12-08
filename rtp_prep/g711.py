"""G.711 μ-law and A-law decode, matching the CPython audioop formulas."""

from __future__ import annotations

import numpy as np

_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635
_ULAW_EXP = np.array(
    [
        0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
        5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    ],
    dtype=np.uint8,
)


def decode_ulaw(payload: bytes) -> np.ndarray:
    """μ-law bytes → int16 PCM. RTP clock for PCMU is 8 kHz."""
    law = np.bitwise_and(
        np.bitwise_not(np.frombuffer(payload, dtype=np.uint8)),
        np.uint8(0xFF),
    )
    sign = (law & np.uint8(0x80)) != 0
    exponent = ((law >> 4) & np.uint8(0x07)).astype(np.int32)
    mantissa = (law & np.uint8(0x0F)).astype(np.int32)
    magnitude = ((mantissa << 3) + _ULAW_BIAS) << exponent
    sample = np.where(sign, _ULAW_BIAS - magnitude, magnitude - _ULAW_BIAS)
    return sample.astype(np.int16)


def encode_ulaw(pcm: np.ndarray) -> bytes:
    """int16 PCM → μ-law. The receiver does not call this; tests do."""
    sample = np.clip(pcm.astype(np.int32), -32768, 32767)
    mask = np.where(sample < 0, np.int32(0x7F), np.int32(0xFF))
    magnitude = np.minimum(np.abs(sample), _ULAW_CLIP) + _ULAW_BIAS
    exponent = _ULAW_EXP[(magnitude >> 7) & 0xFF].astype(np.int32)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    combined = ((exponent << 4) | mantissa) & 0xFF
    encoded = np.bitwise_and(np.bitwise_xor(combined, mask), 0xFF).astype(np.uint8)
    return encoded.tobytes()


def decode_alaw(payload: bytes) -> np.ndarray:
    """A-law bytes → int16 PCM. RTP clock for PCMA is 8 kHz."""
    law = np.frombuffer(payload, dtype=np.uint8) ^ np.uint8(0x55)
    nibble = (law & np.uint8(0x0F)).astype(np.int32)
    segment = ((law >> 4) & np.uint8(0x07)).astype(np.int32)
    base = nibble + nibble + 1
    magnitude = np.where(segment > 0, (base + 32) << (segment + 2), base << 3)
    sign = (law & np.uint8(0x80)) != 0
    sample = np.where(sign, magnitude, -magnitude)
    return sample.astype(np.int16)
