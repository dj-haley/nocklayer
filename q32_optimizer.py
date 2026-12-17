from __future__ import annotations

import hashlib
import math
from typing import Any
import numpy as np

Q16_MIN = -0x80000000
Q16_MAX = 0x7FFFFFFF
B_SHIFT = 24
B_ONE = 1 << B_SHIFT  # 16,777,216 (1.0 in Q0.24)
B_HALF = 1 << (B_SHIFT - 1)


def _vec_isqrt_u64(x_u64: np.ndarray) -> np.ndarray:
    """Exact 32-iteration binary restoring integer square root for uint64 arrays (pure integer)."""
    x = np.asarray(x_u64, dtype=np.uint64).copy()
    res = np.zeros_like(x, dtype=np.uint64)
    bit = np.uint64(1) << np.uint64(62)
    for _ in range(32):
        cand = res + bit
        ge = x >= cand
        x = np.where(ge, x - cand, x)
        res = np.where(ge, (res >> np.uint64(1)) + bit, res >> np.uint64(1))
        bit >>= np.uint64(2)
    return res


def _iter_trainable_params(
    weights: dict[str, Any], tie_word_embeddings: bool
) -> list[tuple[str, np.ndarray]]:
    """Returns canonical ordered (name, array) list for all trainable parameters."""
    params: list[tuple[str, np.ndarray]] = [("tok_emb", weights["tok_emb"])]
    for l_idx, lw in enumerate(weights["layers"]):
        for k in sorted(lw.keys()):
            params.append((f"layer_{l_idx}.{k}", lw[k]))
    params.append(("final_norm_g", weights["final_norm_g"]))
    if not tie_word_embeddings and "w_vocab" in weights:
        params.append(("w_vocab", weights["w_vocab"]))
    return params


def _iter_grads_map(grads: dict[str, Any]) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {
        "tok_emb": grads["tok_emb"],
        "final_norm_g": grads["final_norm_g"],
    }
    if "w_vocab" in grads:
        flat["w_vocab"] = grads["w_vocab"]
    for l_idx, lg in enumerate(grads["layers"]):
        for k, arr in lg.items():
            flat[f"layer_{l_idx}.{k}"] = arr
    return flat


def _should_weight_decay(name: str, arr: np.ndarray) -> bool:
    """Standard AdamW mask: skip 1D norm gains (*_norm_g) and biases (bq, bk, bv)."""
    if arr.ndim < 2:
        return False
    leaf = name.split(".")[-1]
    if leaf.endswith("_norm_g") or leaf in ("bq", "bk", "bv"):
        return False
    return True


def _unscale_grad_to_q32(g_q16: np.ndarray, grad_scale_shift: int) -> np.ndarray:
    """Exact integer unscaling from Q16.16 (scaled by 2^grad_scale_shift) to Q32.32 int64."""
    g_i64 = np.asarray(g_q16, dtype="<i4").astype(np.int64)
    net_shift = 16 - int(grad_scale_shift)
    if net_shift >= 0:
        return g_i64 << np.int64(net_shift)
    rshift = -net_shift
    half = np.int64(1 << (rshift - 1))
    return (g_i64 + half) >> np.int64(rshift)


def _sync_master_to_q16(master_q32: np.ndarray, active_q16: np.ndarray) -> None:
    """Round-half-up Q32.32 int64 master weights into active <i4 Q16.16 array in-place."""
    rounded = (master_q32 + np.int64(1 << 15)) >> np.int64(16)
    clamped = np.clip(rounded, Q16_MIN, Q16_MAX).astype("<i4")
    active_q16[...] = clamped


class Q32AdamW:
    """100% deterministic pure-integer Q32.32 master-weight AdamW optimizer (zero float ops in step)."""

    def __init__(
        self,
        weights: dict[str, Any],
        *,
        tie_word_embeddings: bool = False,
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-6,
        weight_decay: float = 0.01,
    ) -> None:
        self.weights = weights
        self.tie_word_embeddings = bool(tie_word_embeddings)

        # Quantize hyperparameters once at init into exact fixed-point integer constants
        self.lr_q32: int = max(1, int(round(lr * (1 << 32))))
        self.beta1_q24: int = int(round(beta1 * B_ONE))
        self.beta2_q24: int = int(round(beta2 * B_ONE))
        self.one_minus_b1_q24: int = B_ONE - self.beta1_q24
        self.one_minus_b2_q24: int = B_ONE - self.beta2_q24
        self.eps_q28: int = max(1, int(round(eps * (1 << 28))))
        self.wd_lr_q32: int = int(round(lr * weight_decay * (1 << 32)))

        self.step_count: int = 0
        self.b1_pow_q24: int = B_ONE
        self.b2_pow_q24: int = B_ONE

        self._params: list[tuple[str, np.ndarray]] = _iter_trainable_params(
            weights, self.tie_word_embeddings
        )
        self.master: dict[str, np.ndarray] = {}
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self._wd_mask: dict[str, bool] = {}

        for name, arr in self._params:
            self.master[name] = np.asarray(arr, dtype="<i4").astype(np.int64) << np.int64(16)
            self.m[name] = np.zeros(arr.shape, dtype=np.int64)
            self.v[name] = np.zeros(arr.shape, dtype=np.uint64)
            self._wd_mask[name] = _should_weight_decay(name, arr)

    def step(self, grads: dict[str, Any], *, grad_scale_shift: int = 4) -> None:
        """Pure-integer AdamW update on Q32.32 master weights, syncing back to Q16.16 weights."""
        self.step_count += 1
        self.b1_pow_q24 = (self.b1_pow_q24 * self.beta1_q24 + B_HALF) >> B_SHIFT
        self.b2_pow_q24 = (self.b2_pow_q24 * self.beta2_q24 + B_HALF) >> B_SHIFT

        bc1_q24 = max(1, B_ONE - self.b1_pow_q24)
        bc2_q24 = max(1, B_ONE - self.b2_pow_q24)
        sqrt_bc2_q24 = max(1, math.isqrt(bc2_q24 << B_SHIFT))

        # Exact integer step scale = lr / (1 - beta1^t) in Q32.32
        step_scale_q32 = ((self.lr_q32 * B_ONE) + (bc1_q24 >> 1)) // bc1_q24

        grad_map = _iter_grads_map(grads)
        b1_rem = np.int64(self.one_minus_b1_q24)
        b2_rem = np.uint64(self.one_minus_b2_q24)
        b_half_i64 = np.int64(B_HALF)
        b_half_u64 = np.uint64(B_HALF)
        wd_lr = np.int64(self.wd_lr_q32)
        eps_u64 = np.uint64(self.eps_q28)
        sqrt_bc2_u64 = np.uint64(sqrt_bc2_q24)
        sqrt_bc2_half = np.uint64(sqrt_bc2_q24 >> 1)
        scale_u64 = np.uint64(step_scale_q32)

        for name, active_w in self._params:
            g_q32 = _unscale_grad_to_q32(grad_map[name], grad_scale_shift)
            master = self.master[name]
            m = self.m[name]
            v = self.v[name]

            # 1. Decoupled weight decay on master (Q32.32)
            if self._wd_mask[name] and self.wd_lr_q32 > 0:
                decay = ((master >> np.int64(16)) * wd_lr + np.int64(1 << 15)) >> np.int64(16)
                master = master - decay

            # 2. First moment m (Q32.32): m += (1 - beta1) * (g - m)
            m = m + ((b1_rem * (g_q32 - m) + b_half_i64) >> np.int64(B_SHIFT))

            # 3. Second moment v (Q24.40 uint64): v = beta2 * v + (1 - beta2) * g^2
            # Split-multiply avoids Q0.64 uint64 wrap when (1 - beta2) * g^2 >= 1.0 (e.g. beta2=0.95).
            abs_g = np.where(g_q32 < 0, -g_q32, g_q32).astype(np.uint64)
            g_q20 = (abs_g + np.uint64(1 << 11)) >> np.uint64(12)
            g_sq_q40 = g_q20 * g_q20
            b_mask = np.uint64(B_ONE - 1)
            b_sh = np.uint64(B_SHIFT)
            v_decay = ((v >> b_sh) * b2_rem) + ((((v & b_mask) * b2_rem) + b_half_u64) >> b_sh)
            g_term = (
                ((g_sq_q40 >> b_sh) * b2_rem)
                + ((((g_sq_q40 & b_mask) * b2_rem) + b_half_u64) >> b_sh)
            )
            v = v - v_decay + g_term

            # 4. Exact integer sqrt(v_hat) in Q28 via 32-iter binary restoring isqrt
            sqrt_v_q20 = _vec_isqrt_u64(v)
            sqrt_vhat_q28 = (
                (sqrt_v_q20 << np.uint64(32)) + sqrt_bc2_half
            ) // sqrt_bc2_u64
            denom_q28 = sqrt_vhat_q28 + eps_u64

            # 5. Update master in Q32.32: master -= sign(m) * (|m| * step_scale) / denom
            m_neg = m < 0
            abs_m_q28 = (np.where(m_neg, -m, m).astype(np.uint64) + np.uint64(8)) >> np.uint64(4)
            delta_q32 = (abs_m_q28 * scale_u64 + (denom_q28 >> np.uint64(1))) // denom_q28
            signed_delta = np.where(m_neg, -delta_q32.astype(np.int64), delta_q32.astype(np.int64))
            master = master - signed_delta

            self.master[name] = master
            self.m[name] = m
            self.v[name] = v
            _sync_master_to_q16(master, active_w)

    def weights_sha256(self) -> str:
        """Deterministic SHA-256 over all Q32.32 master weights and active Q16.16 weights."""
        h = hashlib.sha256()
        for name, active_w in self._params:
            h.update(name.encode("utf-8"))
            h.update(np.ascontiguousarray(self.master[name], dtype="<i8").tobytes())
            h.update(np.ascontiguousarray(active_w, dtype="<i4").tobytes())
        return h.hexdigest()


class Q32SGDMomentum:
    """100% deterministic pure-integer Q32.32 master-weight SGD with momentum."""

    def __init__(
        self,
        weights: dict[str, Any],
        *,
        tie_word_embeddings: bool = False,
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        self.weights = weights
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.lr_q32: int = max(1, int(round(lr * (1 << 32))))
        self.mom_q24: int = int(round(momentum * B_ONE))
        self.wd_q24: int = int(round(weight_decay * B_ONE))
        self.step_count: int = 0

        self._params = _iter_trainable_params(weights, self.tie_word_embeddings)
        self.master: dict[str, np.ndarray] = {}
        self.buf: dict[str, np.ndarray] = {}
        self._wd_mask: dict[str, bool] = {}
        for name, arr in self._params:
            self.master[name] = np.asarray(arr, dtype="<i4").astype(np.int64) << np.int64(16)
            self.buf[name] = np.zeros(arr.shape, dtype=np.int64)
            self._wd_mask[name] = _should_weight_decay(name, arr)

    def step(self, grads: dict[str, Any], *, grad_scale_shift: int = 4) -> None:
        self.step_count += 1
        grad_map = _iter_grads_map(grads)
        mom_i64 = np.int64(self.mom_q24)
        wd_i64 = np.int64(self.wd_q24)
        lr_i64 = np.int64(self.lr_q32)

        for name, active_w in self._params:
            g_q32 = _unscale_grad_to_q32(grad_map[name], grad_scale_shift)
            master = self.master[name]
            if self._wd_mask[name] and self.wd_q24 > 0:
                g_q32 = g_q32 + (((master >> np.int64(8)) * wd_i64 + np.int64(1 << 15)) >> np.int64(16))
            if self.step_count == 1 or self.mom_q24 == 0:
                buf = g_q32
            else:
                buf = ((mom_i64 * self.buf[name] + np.int64(B_HALF)) >> np.int64(B_SHIFT)) + g_q32
            delta = ((buf >> np.int64(16)) * lr_i64 + np.int64(1 << 15)) >> np.int64(16)
            master = master - delta
            self.buf[name] = buf
            self.master[name] = master
            _sync_master_to_q16(master, active_w)

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        for name, active_w in self._params:
            h.update(name.encode("utf-8"))
            h.update(np.ascontiguousarray(self.master[name], dtype="<i8").tobytes())
            h.update(np.ascontiguousarray(active_w, dtype="<i4").tobytes())
        return h.hexdigest()


class Float64AdamW:
    """Exact float64 reference AdamW optimizer matching Q32AdamW hyperparameters and WD mask."""

    def __init__(
        self,
        trainer: Any,
        *,
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-6,
        weight_decay: float = 0.01,
    ) -> None:
        self.trainer = trainer
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0

        self._params: list[tuple[str, np.ndarray]] = [("tok_emb", trainer.tok_emb)]
        for l_idx, lw in enumerate(trainer.layers):
            for k in sorted(lw.keys()):
                self._params.append((f"layer_{l_idx}.{k}", lw[k]))
        self._params.append(("final_norm_g", trainer.final_norm_g))
        if not trainer.cfg.tie_word_embeddings:
            self._params.append(("w_vocab", trainer.w_vocab))

        self.m: dict[str, np.ndarray] = {
            name: np.zeros_like(arr, dtype=np.float64) for name, arr in self._params
        }
        self.v: dict[str, np.ndarray] = {
            name: np.zeros_like(arr, dtype=np.float64) for name, arr in self._params
        }
        self._wd_mask: dict[str, bool] = {
            name: _should_weight_decay(name, arr) for name, arr in self._params
        }

    def step(self, grads: dict[str, Any]) -> None:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1**self.step_count)
        bc2 = 1.0 - (self.beta2**self.step_count)
        grad_map = _iter_grads_map(grads)

        for name, param in self._params:
            g = grad_map[name]
            if self._wd_mask[name] and self.weight_decay > 0.0:
                param -= self.lr * self.weight_decay * param
            m = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            v = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            self.m[name] = m
            self.v[name] = v
            m_hat = m / bc1
            v_hat = v / bc2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


__all__ = [
    "Float64AdamW",
    "Q32AdamW",
    "Q32SGDMomentum",
    "_vec_isqrt_u64",
]
