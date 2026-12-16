"""AtlasDecisionCartridge v1: single-pass calibrated decision schema,
Platt/temperature calibration, Decision Score abstention gating, and
order-invariance permutation debiasing.

Aligned with:
  - `/v1/embeddings` zero-KV prefill contract
  - `AtlasCartridge v1` fail-closed SHA-256 manifest contract
  - Optional `anti_cart` negative-space cartridge reference
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

CARTRIDGE_SCHEMA_VERSION = "atlas-decision-cartridge/v1"
ABSTAIN_LABEL = "ABSTAIN"
OPTION_LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(logits, axis=axis))


def apply_platt_calibration(
    raw_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    bias: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Apply scalar Platt temperature scaling (+ optional per-class bias) to raw option logits."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"Calibration temperature must be finite and > 0, got {temperature}")
    arr = np.asarray(raw_logits, dtype=np.float64)
    scaled = arr / float(temperature)
    if bias is not None:
        b = np.asarray(bias, dtype=np.float64)
        if b.shape[-1] != arr.shape[-1]:
            raise ValueError(f"Calibration bias dim {b.shape} != logits dim {arr.shape[-1]}")
        scaled = scaled + b
    return softmax(scaled, axis=-1)


def decision_score(
    y_true: Sequence[int],
    y_pred: Sequence[Optional[int]],
    *,
    wrong_penalty: float = 1.0,
) -> float:
    """Calibrated Decision Score: +1 correct, 0 ABSTAIN (`None`), -wrong_penalty wrong."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have identical non-zero length")
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        if yp is None:
            total += 0.0
        elif int(yp) == int(yt):
            total += 1.0
        else:
            total -= float(wrong_penalty)
    return total / float(len(y_true))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: Sequence[int],
    *,
    n_bins: int = 15,
) -> float:
    """Standard top-label Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins."""
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] != yt.shape[0] or p.shape[0] == 0:
        raise ValueError(f"Invalid shapes for ECE: probs={p.shape}, y_true={yt.shape}")
    conf = np.max(p, axis=-1)
    pred = np.argmax(p, axis=-1)
    acc = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.shape[0])
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def brier_score(probs: np.ndarray, y_true: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(p.shape[0]), yt] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))


def decide_with_abstention(
    probs: np.ndarray,
    abstain_threshold: float,
) -> Tuple[List[Optional[int]], np.ndarray]:
    """Return `(predicted_index_or_None, max_confidence)` with fail-closed ABSTAIN below `abstain_threshold`."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    confs = np.max(p, axis=-1)
    argm = np.argmax(p, axis=-1)
    preds: List[Optional[int]] = [
        None if float(c) < float(abstain_threshold) else int(idx)
        for c, idx in zip(confs, argm)
    ]
    return preds, confs


def fit_platt_calibration_and_threshold(
    calib_logits: np.ndarray,
    calib_labels: Sequence[int],
    *,
    wrong_penalty: float = 1.0,
    fit_bias: bool = False,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
) -> Dict[str, Any]:
    """Fit Platt temperature `T` (and optional bias) via convex NLL strictly on `calib` split,
    then select abstention threshold `tau` strictly on `calib` to maximize Decision Score."""
    logits = np.asarray(calib_logits, dtype=np.float64)
    y = np.asarray(calib_labels, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[0] != y.shape[0] or logits.shape[0] < 4:
        raise ValueError(f"Need >= 4 calibration rows, got logits={logits.shape}, y={y.shape}")
    n, k = logits.shape

    def _nll(params: np.ndarray) -> float:
        log_t = float(params[0])
        temp = math.exp(log_t)
        scaled = logits / temp
        if fit_bias:
            scaled = scaled + params[1:]
        lsm = log_softmax(scaled, axis=-1)
        nll = -float(np.mean(lsm[np.arange(n), y]))
        # Tiny L2 tie-breaker on bias only
        if fit_bias:
            nll += 1e-4 * float(np.sum(params[1:] ** 2))
        return nll

    init = np.zeros((1 + k) if fit_bias else 1, dtype=np.float64)
    bounds = [(math.log(min_temp), math.log(max_temp))] + ([(-5.0, 5.0)] * k if fit_bias else [])
    res = minimize(_nll, init, method="L-BFGS-B", bounds=bounds)
    temp_star = float(math.exp(res.x[0]))
    bias_star = [float(v) for v in res.x[1:]] if fit_bias else None

    raw_probs = softmax(logits, axis=-1)
    cal_probs = apply_platt_calibration(logits, temperature=temp_star, bias=bias_star)

    # Optimal Bayes threshold for symmetric/asymmetric Decision Score is wrong_penalty / (1 + wrong_penalty);
    # also sweep empirical calib grid and pick the threshold maximizing Decision Score (ties -> higher coverage).
    grid = sorted(set([0.0] + [round(x, 3) for x in np.linspace(0.25, 0.99, 149)] + [wrong_penalty / (1.0 + wrong_penalty)]))
    best_tau = 0.0
    best_key = (-1e9, -1e9)
    for tau in grid:
        preds, _ = decide_with_abstention(cal_probs, tau)
        ds = decision_score(y, preds, wrong_penalty=wrong_penalty)
        cov = sum(1 for p in preds if p is not None) / float(n)
        key = (round(ds, 9), cov)
        if key > best_key:
            best_key = key
            best_tau = float(tau)

    raw_preds = [int(i) for i in np.argmax(raw_probs, axis=-1)]
    cal_preds, _ = decide_with_abstention(cal_probs, best_tau)
    return {
        "temperature": round(temp_star, 6),
        "bias": [round(b, 6) for b in bias_star] if bias_star is not None else None,
        "abstain_threshold": round(best_tau, 4),
        "wrong_penalty": float(wrong_penalty),
        "calib_rows": int(n),
        "num_classes": int(k),
        "raw_nll": round(float(-np.mean(log_softmax(logits, axis=-1)[np.arange(n), y])), 6),
        "calibrated_nll": round(float(res.fun), 6),
        "raw_ece": round(expected_calibration_error(raw_probs, y), 6),
        "calibrated_ece": round(expected_calibration_error(cal_probs, y), 6),
        "raw_brier": round(brier_score(raw_probs, y), 6),
        "calibrated_brier": round(brier_score(cal_probs, y), 6),
        "raw_decision_score": round(decision_score(y, raw_preds, wrong_penalty=wrong_penalty), 6),
        "calibrated_decision_score": round(decision_score(y, cal_preds, wrong_penalty=wrong_penalty), 6),
        "calibrated_coverage": round(sum(1 for p in cal_preds if p is not None) / float(n), 6),
    }


def build_cyclic_permutations(num_options: int, *, mode: str = "cyclic") -> List[List[int]]:
    """Build deterministic option-order permutations for AA-Symmetry debiasing.

    Returns list of permutations `perm`, where `perm[slot] = canonical_option_index`.
    """
    if num_options < 2:
        raise ValueError(f"Need >= 2 options for permutation debiasing, got {num_options}")
    if mode == "none":
        return [list(range(num_options))]
    if mode == "reverse":
        return [list(range(num_options)), list(reversed(range(num_options)))]
    if mode == "cyclic":
        return [[(slot + shift) % num_options for slot in range(num_options)] for shift in range(num_options)]
    raise ValueError(f"Unsupported permutation mode: {mode!r}")


def aggregate_permuted_option_logits(
    permuted_slot_logits: Sequence[Sequence[float]],
    permutations: Sequence[Sequence[int]],
    *,
    temperature: float = 1.0,
    bias: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Map permuted slot logprobs back to canonical option indices and average in log-probability space.

    Because every canonical option appears in every slot position with equal weight under cyclic
    permutations, any additive slot-position bias `b_slot` cancels identically across all options.
    """
    if len(permuted_slot_logits) != len(permutations) or len(permutations) == 0:
        raise ValueError("Mismatched permuted_slot_logits and permutations")
    k = len(permutations[0])
    canonical_logp_sum = np.zeros((k,), dtype=np.float64)
    per_perm_canonical_winners: List[int] = []

    for slot_logits, perm in zip(permuted_slot_logits, permutations):
        if len(slot_logits) != k or len(perm) != k:
            raise ValueError("Inconsistent option cardinality across permutations")
        slot_lsm = log_softmax(np.asarray(slot_logits, dtype=np.float64) / float(temperature), axis=-1)
        canon_lsm = np.empty((k,), dtype=np.float64)
        for slot_idx, canon_idx in enumerate(perm):
            canon_lsm[canon_idx] = slot_lsm[slot_idx]
        canonical_logp_sum += canon_lsm
        per_perm_canonical_winners.append(int(np.argmax(canon_lsm)))

    avg_logp = canonical_logp_sum / float(len(permutations))
    if bias is not None:
        avg_logp = avg_logp + np.asarray(bias, dtype=np.float64)
    probs = softmax(avg_logp, axis=-1)
    # Disagreement across permutations indicates raw positional bias before debiasing
    winner_set = set(per_perm_canonical_winners)
    return {
        "canonical_logprobs": [round(float(x), 6) for x in log_softmax(avg_logp, axis=-1)],
        "canonical_probs": [round(float(x), 6) for x in probs],
        "debiased_winner": int(np.argmax(probs)),
        "debiased_confidence": float(np.max(probs)),
        "per_permutation_winners": per_perm_canonical_winners,
        "raw_position_disagreement": len(winner_set) > 1,
    }


@dataclass(frozen=True)
class AtlasDecisionCartridge:
    """Self-contained, SHA-256 verifiable decision cartridge compatible with `/v1/embeddings`, `AtlasCartridge v1`, and `anti_cart`."""

    cartridge_id: str
    schema_version: str = CARTRIDGE_SCHEMA_VERSION
    cart_kind: str = "decision_calibrator"  # aligns with AtlasCartridge v1 cart_kind taxonomy
    base_model_id: str = "thinkingmachines/Inkling-2-Mini"
    temperature: float = 1.0
    bias: Optional[List[float]] = None
    abstain_threshold: float = 0.50
    wrong_penalty: float = 1.0
    permutation_mode: str = "cyclic"
    enable_data_fence: bool = True
    enable_verified_ledger_gate: bool = True
    # Optional companion cartridge links (/v1/embeddings, AtlasCartridge v1, anti_cart)
    embeddings_endpoint: str = "/v1/embeddings"
    anti_cart_id: Optional[str] = None
    anti_cart_sha256: Optional[str] = None
    ocr_cartridge_id: str = "got_ocr2_019gb"
    asr_engine_id: str = "faster_whisper_word_timestamps"
    calib_manifest_sha256: str = ""
    calib_metrics: Dict[str, Any] = field(default_factory=dict)
    # Optional v3 provenance pins (defaults empty for full v1/v2 backward compatibility)
    model_weight_sha256: str = ""
    tokenizer_sha256: str = ""
    engine_id: str = ""
    method_name: str = "single_pass_option_logits"

    def canonical_payload_bytes(self) -> bytes:
        d = asdict(self)
        return json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def digest_sha256(self) -> str:
        return sha256_bytes(self.canonical_payload_bytes())

    def save(self, out_path: Path) -> Dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["cartridge_sha256"] = self.digest_sha256()
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        out_path.write_bytes(raw)
        return {
            "path": str(out_path),
            "bytes": len(raw),
            "file_sha256": sha256_bytes(raw),
            "cartridge_sha256": payload["cartridge_sha256"],
        }

    @classmethod
    def load(cls, in_path: Path, *, expected_cartridge_sha256: Optional[str] = None) -> "AtlasDecisionCartridge":
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        recorded_sha = str(raw.pop("cartridge_sha256", ""))
        if str(raw.get("schema_version", "")) != CARTRIDGE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported cartridge schema_version: {raw.get('schema_version')!r}")
        cart = cls(**raw)
        computed_sha = cart.digest_sha256()
        if recorded_sha and recorded_sha != computed_sha:
            raise ValueError(
                f"AtlasDecisionCartridge integrity violation: recorded {recorded_sha} != computed {computed_sha}"
            )
        if expected_cartridge_sha256 and computed_sha != expected_cartridge_sha256:
            raise ValueError(
                f"AtlasDecisionCartridge pin mismatch: {computed_sha} != {expected_cartridge_sha256}"
            )
        return cart
