"""The two arithmetics the golden methods run in.

The methods in :mod:`dau_optimizer.golden` are written once against this
small interface, so the float64 run and the integer run are the same
iteration and their difference is quantization error alone.

:class:`FixedPoint` is the exact integer model. Every value is a signed
``word_bits`` integer with ``fractional_bits`` fractional bits. A product is
formed exactly, accumulated exactly (a matrix-vector product sums full-width
products, as a DSP cascade does), rounded once to nearest with ties up (add
half an LSB, arithmetic shift) and saturated to the word. Any saturation sets
the sticky :attr:`FixedPoint.overflow` flag. There is no division.
"""

from __future__ import annotations

import numpy as np

__all__ = ("FixedPoint", "Float64")


class Float64:
    """IEEE double arithmetic with the :class:`FixedPoint` interface."""

    overflow = False

    def quantize(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float64)

    def quantize_bound(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float64)

    def dequantize(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float64)

    def zeros(self, n: int) -> np.ndarray:
        return np.zeros(n)

    def matvec(self, m: np.ndarray, x: np.ndarray) -> np.ndarray:
        return m @ x

    def mul(self, a, b) -> np.ndarray:
        return a * b

    def add(self, a, b) -> np.ndarray:
        return a + b

    def sub(self, a, b) -> np.ndarray:
        return a - b

    def half(self, a):
        return a * 0.5


class FixedPoint:
    """Exact signed fixed-point arithmetic, Q(word_bits - fractional_bits).fractional_bits.

    One instance per solve: :attr:`overflow` is sticky.
    """

    def __init__(self, word_bits: int, fractional_bits: int) -> None:
        if not 2 <= word_bits <= 32:
            raise ValueError(f"word_bits must be in [2, 32], got {word_bits}")
        if not 0 <= fractional_bits < word_bits:
            raise ValueError(f"fractional_bits must be in [0, word_bits), got {fractional_bits}")
        self.word_bits = word_bits
        self.fractional_bits = fractional_bits
        self.maximum = (1 << (word_bits - 1)) - 1
        self.minimum = -(1 << (word_bits - 1))
        self.overflow = False

    def _saturate(self, v: np.ndarray) -> np.ndarray:
        if np.any(v > self.maximum) or np.any(v < self.minimum):
            self.overflow = True
        return np.clip(v, self.minimum, self.maximum).astype(np.int64)

    def _round(self, v):
        """Drop ``fractional_bits`` from a double-width value, to nearest, ties up."""
        f = self.fractional_bits
        return (v + (1 << (f - 1))) >> f if f else v

    def quantize(self, a) -> np.ndarray:
        """Round reals to the format; a value that does not fit overflows."""
        scaled = np.round(np.asarray(a, dtype=np.float64) * (1 << self.fractional_bits))
        if np.any(scaled > self.maximum) or np.any(scaled < self.minimum):
            self.overflow = True
        return np.clip(scaled, self.minimum, self.maximum).astype(np.int64)

    def quantize_bound(self, a) -> np.ndarray:
        """Like :meth:`quantize`, but an infinite bound saturates without overflow."""
        a = np.asarray(a, dtype=np.float64)
        finite = np.isfinite(a)
        out = np.where(a > 0, self.maximum, self.minimum).astype(np.int64)
        out[finite] = self.quantize(a[finite])
        return out

    def dequantize(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float64) / (1 << self.fractional_bits)

    def zeros(self, n: int) -> np.ndarray:
        return np.zeros(n, dtype=np.int64)

    def matvec(self, m: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``m @ x`` accumulated exactly, rounded once per output.

        ``m`` is split into 16-bit limbs so that each partial sum fits int64
        for any ``word_bits <= 32`` and up to 2**15 columns; the limbs are
        recombined in Python integers, one per output.
        """
        low = m & 0xFFFF
        high = m >> 16
        exact = (high @ x).astype(object) * 0x10000 + (low @ x).astype(object)
        return self._saturate(np.array(self._round(exact), dtype=object))

    def mul(self, a, b) -> np.ndarray:
        """Elementwise product; two words multiply exactly in int64."""
        return self._saturate(self._round(np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)))

    def add(self, a, b) -> np.ndarray:
        return self._saturate(np.asarray(a, dtype=np.int64) + b)

    def sub(self, a, b) -> np.ndarray:
        return self._saturate(np.asarray(a, dtype=np.int64) - b)

    def half(self, a):
        """Halve with an arithmetic shift (floor), as the hardware does."""
        return a >> 1
