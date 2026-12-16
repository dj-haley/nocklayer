from __future__ import annotations

import math
import numpy as np

from emit_q16_silu_spv import (
    GATE_FRAC_BITS,
    GATE_HALF,
    GATE_ONE,
    Q_ONE,
    Q_SHIFT,
    _emit_symmetric_gated_activation_spv,
)

# GELU contract: exact Gaussian CDF Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
# 513-entry Q0.24 LUT on [0, 8.0] (step = 1/64 = 0.015625)
GELU_CUTOFF_Q16 = 8 << Q_SHIFT  # 8.0 in Q16.16 (2^19)
GELU_LUT_SIZE = 512
GELU_SUB_BITS = 10  # 2^19 / 512 = 2^10
GELU_SUB_MASK = (1 << GELU_SUB_BITS) - 1
GELU_SUB_HALF = 1 << (GELU_SUB_BITS - 1)

_SQRT2 = math.sqrt(2.0)

GELU_CDF_LUT_Q24: tuple[int, ...] = tuple(
    int(round(0.5 * (1.0 + math.erf((i / 64.0) / _SQRT2)) * GATE_ONE))
    for i in range(GELU_LUT_SIZE + 1)
)


class SpirvQ16GeluEmitter:
    """Emits raw uint32 SPIR-V words for deterministic Q16.16 GELU(x) = x * Phi(x)."""

    def __init__(self, local_size_x: int = 64) -> None:
        if local_size_x <= 0:
            raise ValueError("Workgroup local_size_x must be positive")
        self.local_size_x = int(local_size_x)

    def emit(self) -> np.ndarray:
        return _emit_symmetric_gated_activation_spv(
            lut_q24=GELU_CDF_LUT_Q24,
            cutoff_q16=GELU_CUTOFF_Q16,
            sub_bits=GELU_SUB_BITS,
            local_size_x=self.local_size_x,
        )


__all__ = [
    "GATE_FRAC_BITS",
    "GATE_HALF",
    "GATE_ONE",
    "GELU_CDF_LUT_Q24",
    "GELU_CUTOFF_Q16",
    "GELU_LUT_SIZE",
    "GELU_SUB_BITS",
    "GELU_SUB_HALF",
    "GELU_SUB_MASK",
    "Q_ONE",
    "Q_SHIFT",
    "SpirvQ16GeluEmitter",
]


if __name__ == "__main__":
    words = SpirvQ16GeluEmitter(local_size_x=64).emit()
    print(f"Emitted {words.size} uint32 words ({words.nbytes} bytes)")
    with open("q16_gelu.spv", "wb") as f:
        f.write(words.astype("<u4").tobytes())
