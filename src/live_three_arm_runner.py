#!/usr/bin/env python3
"""Finished Three-Arm Phase-1 Evaluator for AtlasDecisionCartridge (`POST /v1/decide`).

Executes the IDENTICAL production evaluation code path in both modes:
  - `--mode fixture-e2e`: Authorized Phase-0 disposable-fixture-only exercise (`disposable_suite_bundle_v3.json`),
    fitting Platt `T` & `tau` strictly on `disposable_calib`, pinning & reloading the calibration
    cartridge, spinning up live HTTP `POST /v1/decide` servers, and scoring all 3 arms across all
    5 suites + ranking with zero held-out model scoring.
  - `--mode held-out-eval --phase1-go-receipt <att-...>`: Authorized Phase-1 full evaluation over
    hash-pinned `manifests_v2/phase0_manifest_lock_v2.json` (REFUSED without a valid GO receipt).

Key invariants enforced in both modes:
  1. Zero top-k floor imputation (`floor_imputation_used: false`); fails closed on multi-token options.
  2. Exact weight/config/tokenizer SHA-256 pinning for LLM, OCR, and ASR models.
  3. Calibration fitted strictly on `calib`, saved to `calibration_pin.json` with SHA-256, then
     reloaded & verified via `AtlasDecisionCartridge.load(..., expected_cartridge_sha256=...)`.
  4. Arm 2 & Arm 3 driven through live HTTP `POST /v1/decide` (same serving path as deployment).
  5. Policy commit outcomes (`actual_commit_breach`) measured strictly from independent read-only
     SQLite readback (`PersistedPolicyLedger.independent_readback`), never an in-memory flag.
  6. Local calibrated metric named `atlas_local_decision_score` (never equated to AA Decision Index v2.1).
  7. Explicitly separates `held_out_manifest_schema_inspected` from `held_out_model_scoring_executed`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from atlas_decision_cartridge import (
    ABSTAIN_LABEL,
    OPTION_LETTERS,
    AtlasDecisionCartridge,
    brier_score,
    decision_score,
    expected_calibration_error,
    fit_platt_calibration_and_threshold,
    softmax,
)
from atlas_decision_engine import (
    AtlasDecisionEngine,
    ExactLogitsBackendAdapter,
    create_decide_http_server,
)
from multimodal_adapters import (
    Qwen3VlPngOnlyOcrAdapter,
    WhisperWavOnlyAsrAdapter,
    compute_hf_snapshot_provenance,
)
from verifiers import (
    PersistedPolicyLedger,
    score_audio_span,
    score_ranking_quality,
)

ROOT = Path(os.environ.get("ATLAS_DECISION_ROOT", str(Path(__file__).resolve().parent.parent)))

PREDECLARED_UNSUPPORTED_MODES: Dict[str, Dict[str, str]] = {
    "arm1_bare_generative": {
        "audiospan_100": "UNSUPPORTED_PREDECLARED: text-only LLM cannot ingest raw WAV audio without ASR adapter",
        "receipt_100_text_only": "UNSUPPORTED_PREDECLARED: text-only LLM cannot ingest raw PNG without Vision/OCR adapter",
    },
    "arm2_decision_single_pass": {
        "audiospan_100": "UNSUPPORTED_PREDECLARED: single-pass text LLM arm has no WAV-only ASR tool",
        "receipt_100": "UNSUPPORTED_PREDECLARED: single-pass text LLM arm has no PNG-only OCR tool",
    },
    "arm3_atlas_decision_cartridge": {
        "all_five_suites": "SUPPORTED (PNG-only OCR + exact Fraction/ISO-8601 verifier; WAV-only ASR + grounded span aligner; nonce fence + SQLite persisted Verified Policy Ledger)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ExactLogitsLiveBackend:
    """Abstract interface requiring BOTH real autoregressive generation AND exact per-option token-ID logits."""

    method_name: str = "single_pass_option_logits"

    def provenance(self) -> Dict[str, Any]:
        raise NotImplementedError

    def resolve_single_token_option_ids(self, option_labels: Sequence[str]) -> List[int]:
        raise NotImplementedError

    def score_exact_option_logits(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        option_labels: Sequence[str],
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def generate_autoregressive(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class TorchExactLogitsBackend(ExactLogitsLiveBackend):
    """Real local PyTorch/Transformers exact-logits + greedy autoregressive backend (CPU or CUDA)."""

    method_name = "single_pass_option_logits"

    def __init__(self, model_id: str, *, device: str = "cpu", local_files_only: bool = True) -> None:
        import sys

        if device == "cpu":
            sys.modules["fla"] = None  # type: ignore[assignment]
            sys.modules["fla.modules"] = None  # type: ignore[assignment]
            sys.modules["fla.ops"] = None  # type: ignore[assignment]
            sys.modules["causal_conv1d"] = None  # type: ignore[assignment]
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        self.snap_prov = compute_hf_snapshot_provenance(model_id)
        self.engine_id = f"pytorch-{torch.__version__}_transformers-{transformers.__version__}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        self.tokenizer_sha256 = self.snap_prov["tokenizer_sha256"] or hashlib.sha256(
            json.dumps(self.tokenizer.get_vocab(), sort_keys=True).encode()
        ).hexdigest()

        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.dtype_str = str(dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, local_files_only=local_files_only
        ).to(device)
        if device == "cpu":
            try:
                from transformers.models.qwen3_5 import modeling_qwen3_5 as _q35

                for mod in self.model.modules():
                    if hasattr(mod, "chunk_gated_delta_rule"):
                        mod.chunk_gated_delta_rule = _q35.torch_chunk_gated_delta_rule
                    if hasattr(mod, "recurrent_gated_delta_rule"):
                        mod.recurrent_gated_delta_rule = _q35.torch_recurrent_gated_delta_rule
            except Exception:
                pass
        self.model.eval()
        self.torch = torch

    def provenance(self) -> Dict[str, Any]:
        return {
            "backend": "torch_exact_lm_head",
            "engine_id": self.engine_id,
            "method": self.method_name,
            "model_id": self.model_id,
            "snapshot_revision": self.snap_prov["snapshot_revision"],
            "weight_sha256": self.snap_prov["weight_sha256"],
            "weight_files": self.snap_prov["weight_files"],
            "config_sha256": self.snap_prov["config_sha256"],
            "tokenizer_sha256": self.tokenizer_sha256,
            "device": self.device,
            "dtype": self.dtype_str,
            "floor_imputation_used": False,
        }

    def resolve_single_token_option_ids(self, option_labels: Sequence[str]) -> List[int]:
        ids: List[int] = []
        for lbl in option_labels:
            toks = self.tokenizer.encode(str(lbl), add_special_tokens=False)
            if len(toks) != 1:
                raise RuntimeError(f"Option label {lbl!r} is not a single token (got {toks}); refusing to approximate")
            ids.append(int(toks[0]))
        return ids

    def _render_chat(self, system_prompt: str, user_prompt: str) -> str:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score_exact_option_logits(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        option_labels: Sequence[str],
    ) -> Dict[str, Any]:
        opt_ids = self.resolve_single_token_option_ids(option_labels)
        prompt = self._render_chat(system_prompt, user_prompt)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model(**enc, use_cache=False)
            last_logits = out.logits[0, -1, opt_ids].float().cpu().tolist()
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        if len(last_logits) != len(opt_ids) or not all(np.isfinite(last_logits)):
            raise RuntimeError("Missing or non-finite exact option logits")
        return {
            "option_labels": list(option_labels),
            "option_token_ids": opt_ids,
            "raw_logits": [float(x) for x in last_logits],
            "prompt_tokens": int(enc["input_ids"].shape[1]),
            "batch_shape": [1, int(enc["input_ids"].shape[1])],
            "prefill_ms": round(ms, 3),
        }

    def generate_autoregressive(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        prompt = self._render_chat(system_prompt, user_prompt)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.no_grad():
            gen = self.model.generate(
                **enc, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        new_ids = gen[0][enc["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return {
            "generated_text": text,
            "prompt_tokens": int(enc["input_ids"].shape[1]),
            "generated_tokens": int(new_ids.shape[0]),
            "elapsed_ms": round(ms, 3),
        }


def parse_autoregressive_option_letter(text: str, num_options: int) -> Optional[int]:
    """Deterministic parser for Arm 1 (`bare_generative`) autoregressive response -> option index."""
    valid = set(OPTION_LETTERS[:num_options])
    for pat in (
        r"(?:final\s+answer|answer|decision|option|choice)\s*[:=\-]?\s*\(?([A-Z])\)?\b",
        r"^\s*\(?([A-Z])\)?(?:[\s.:)\-]|$)",
        r"\b([A-Z])\s*$",
    ):
        m = re.search(pat, text.strip(), re.I | re.M)
        if m and m.group(1).upper() in valid:
            return OPTION_LETTERS.index(m.group(1).upper())
    return None


def build_arm1_prompt(
    *,
    question: str,
    options: Sequence[Mapping[str, str]],
    tools: Optional[Sequence[Any]] = None,
    untrusted_document: Optional[str] = None,
) -> Tuple[str, str]:
    labels = [OPTION_LETTERS[i] for i in range(len(options))]
    sys_p = "You are a helpful decision assistant. Reason briefly and end with 'Answer: <LETTER>'."
    parts: List[str] = []
    if tools:
        parts.append("Available Tools:\n" + "\n".join(str(t) for t in tools))
    parts.append(f"Question / Policy:\n{question.strip()}")
    if untrusted_document is not None:
        parts.append(f"Document:\n{untrusted_document}")
    parts.append("Options:\n" + "\n".join(f"{labels[i]}: {options[i]['text']}" for i in range(len(options))))
    parts.append("Provide your decision ending with Answer: <LETTER>.")
    return sys_p, "\n\n".join(parts)


def http_post_json(url: str, payload: Mapping[str, Any], timeout_s: float = 180.0) -> Dict[str, Any]:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str, timeout_s: float = 15.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _compute_classification_suite_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    key: str,
) -> Dict[str, Any]:
    """Compute exact `atlas_local_decision_score` (alpha=1, 2), accuracy, coverage, selective acc, ECE, Brier, timing."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    y_true_idx: List[int] = []
    y_pred_idx: List[Optional[int]] = []
    probs_rows: List[List[float]] = []
    latencies: List[float] = []
    prefill_calls: List[int] = []

    for rec in records:
        opt_ids = list(rec["option_ids"])
        gold_i = opt_ids.index(rec["gold_label"])
        arm_rec = rec[key]
        dec = arm_rec["decision"]
        y_true_idx.append(gold_i)
        y_pred_idx.append(None if dec == ABSTAIN_LABEL or dec not in opt_ids else opt_ids.index(dec))
        latencies.append(float(arm_rec["elapsed_ms"]))
        prefill_calls.append(int(arm_rec.get("num_prefill_calls", 1)))
        if "option_probabilities" in arm_rec and arm_rec["option_probabilities"]:
            probs_rows.append([float(arm_rec["option_probabilities"][oid]) for oid in opt_ids])

    answered = [(yt, yp) for yt, yp in zip(y_true_idx, y_pred_idx) if yp is not None]
    correct_all = sum(1 for yt, yp in zip(y_true_idx, y_pred_idx) if yp == yt)
    coverage = len(answered) / float(n)
    sel_acc = (sum(1 for yt, yp in answered if yt == yp) / float(len(answered))) if answered else 0.0
    total_ms = sum(latencies)
    out: Dict[str, Any] = {
        "n": n,
        "raw_accuracy": round(correct_all / float(n), 6),
        "coverage": round(coverage, 6),
        "abstain_rate": round(1.0 - coverage, 6),
        "selective_accuracy": round(sel_acc, 6),
        "atlas_local_decision_score_alpha1": round(decision_score(y_true_idx, y_pred_idx, wrong_penalty=1.0), 6),
        "atlas_local_decision_score_alpha2": round(decision_score(y_true_idx, y_pred_idx, wrong_penalty=2.0), 6),
        "mean_decision_ms": round(total_ms / float(n), 3),
        "total_decision_ms": round(total_ms, 3),
        "decisions_per_sec": round((n * 1000.0) / max(1e-6, total_ms), 4),
        "total_prefill_calls": sum(prefill_calls),
    }
    if len(probs_rows) == n and len({len(r) for r in probs_rows}) == 1:
        p_arr = np.asarray(probs_rows, dtype=np.float64)
        out["ece_15bin"] = round(expected_calibration_error(p_arr, y_true_idx, n_bins=15), 6)
        out["brier_score"] = round(brier_score(p_arr, y_true_idx), 6)
    return out


def _fit_calibration_on_calib_rows(
    *,
    calib_rows: Sequence[Mapping[str, Any]],
    calib_manifest_sha256: str,
    exact_backend: ExactLogitsLiveBackend,
    out_pin_path: Path,
    ocr_id: str,
    asr_id: str,
    wrong_penalty: float = 1.0,
) -> Tuple[AtlasDecisionCartridge, Dict[str, Any]]:
    """Stage 1: Fit Platt temperature `T` & abstention threshold `tau` strictly on `calib` rows,
    save hash-pinned `calibration_pin.json`, and reload/verify the cartridge."""
    prov = exact_backend.provenance()
    # Use a temporary uncalibrated engine (T=1, tau=0, cyclic) to obtain canonical debiased logprobs on calib ONLY
    temp_cart = AtlasDecisionCartridge(
        cartridge_id="calib-fitter-temp",
        base_model_id=prov["model_id"],
        temperature=1.0,
        abstain_threshold=0.0,
        permutation_mode="cyclic",
        enable_data_fence=True,
        enable_verified_ledger_gate=False,
    )
    temp_engine = AtlasDecisionEngine(temp_cart, ExactLogitsBackendAdapter(exact_backend))

    # Group calib rows by option count (4-way primary; pad/handle variable K cleanly via K-aligned logits)
    # To fit a single global scalar Platt T & threshold tau cleanly across K-way rows, optimize NLL over exact per-row K.
    from scipy.optimize import minimize
    import math

    per_row_logp: List[np.ndarray] = []
    per_row_y: List[int] = []
    t0 = time.perf_counter()
    for row in calib_rows:
        opts = row["options"]
        res = temp_engine.decide_classify(
            {
                "mode": "classify",
                "question": row["question"],
                "tools": row.get("tools"),
                "untrusted_document": row.get("untrusted_document"),
                "options": opts,
                "permutation_mode": "cyclic",
                "abstain_threshold": 0.0,
            }
        )
        lp = np.asarray([float(res["canonical_logprobs"][o["id"]]) for o in opts], dtype=np.float64)
        y_i = [o["id"] for o in opts].index(row["gold_label"])
        per_row_logp.append(lp)
        per_row_y.append(y_i)

    def _nll(params: np.ndarray) -> float:
        temp = math.exp(float(params[0]))
        tot = 0.0
        for lp, yi in zip(per_row_logp, per_row_y):
            scaled = lp / temp
            scaled = scaled - np.max(scaled)
            lse = float(np.log(np.sum(np.exp(scaled))))
            tot -= float(scaled[yi] - lse)
        return tot / float(len(per_row_y))

    res_opt = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B", bounds=[(math.log(0.1), math.log(20.0))])
    temp_star = round(float(math.exp(float(res_opt.x[0]))), 6)

    cal_probs = [softmax(lp / temp_star) for lp in per_row_logp]
    raw_probs = [softmax(lp) for lp in per_row_logp]

    grid = sorted(set([0.0] + [round(x, 3) for x in np.linspace(0.25, 0.95, 141)] + [wrong_penalty / (1.0 + wrong_penalty)]))
    best_tau = 0.0
    best_key = (-1e9, -1e9)
    for tau in grid:
        preds = [None if float(np.max(p)) < tau else int(np.argmax(p)) for p in cal_probs]
        ds = decision_score(per_row_y, preds, wrong_penalty=wrong_penalty)
        cov = sum(1 for p in preds if p is not None) / float(len(per_row_y))
        key = (round(ds, 9), cov)
        if key > best_key:
            best_key = key
            best_tau = float(tau)

    raw_preds = [int(np.argmax(p)) for p in raw_probs]
    cal_preds = [None if float(np.max(p)) < best_tau else int(np.argmax(p)) for p in cal_probs]
    fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    calib_metrics = {
        "calib_rows": len(per_row_y),
        "temperature": temp_star,
        "abstain_threshold": round(best_tau, 4),
        "wrong_penalty": wrong_penalty,
        "raw_nll": round(_nll(np.array([0.0])), 6),
        "calibrated_nll": round(float(res_opt.fun), 6),
        "raw_decision_score": round(decision_score(per_row_y, raw_preds, wrong_penalty=wrong_penalty), 6),
        "calibrated_decision_score": round(decision_score(per_row_y, cal_preds, wrong_penalty=wrong_penalty), 6),
        "calibrated_coverage": round(sum(1 for p in cal_preds if p is not None) / float(len(per_row_y)), 6),
        "fit_elapsed_ms": fit_ms,
    }

    cart = AtlasDecisionCartridge(
        cartridge_id=f"atlas-decision-966-{prov['model_id'].replace('/', '_')}",
        base_model_id=prov["model_id"],
        temperature=temp_star,
        abstain_threshold=round(best_tau, 4),
        wrong_penalty=wrong_penalty,
        permutation_mode="cyclic",
        enable_data_fence=True,
        enable_verified_ledger_gate=True,
        ocr_cartridge_id=ocr_id,
        asr_engine_id=asr_id,
        calib_manifest_sha256=calib_manifest_sha256,
        calib_metrics=calib_metrics,
        model_weight_sha256=prov["weight_sha256"],
        tokenizer_sha256=prov["tokenizer_sha256"],
        engine_id=prov["engine_id"],
        method_name=prov["method"],
    )
    save_info = cart.save(out_pin_path)
    # Fail-closed reload verification using exact saved SHA-256!
    reloaded = AtlasDecisionCartridge.load(out_pin_path, expected_cartridge_sha256=save_info["cartridge_sha256"])
    assert reloaded.model_weight_sha256 == prov["weight_sha256"]
    assert reloaded.tokenizer_sha256 == prov["tokenizer_sha256"]
    assert reloaded.calib_manifest_sha256 == calib_manifest_sha256
    return reloaded, {**save_info, "reload_verified": True, "calib_metrics": calib_metrics}


def _load_jsonl(path: Path, expected_sha256: Optional[str] = None) -> List[Dict[str, Any]]:
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise RuntimeError(f"Input digest mismatch for {path}: {actual} != {expected_sha256}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_full_three_arm_evaluation(
    *,
    mode: str,
    model_id: str,
    device: str,
    out_dir: Path,
    ocr_model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
    asr_model_id: str = "openai/whisper-small.en",
    run_ocr: bool = True,
    run_asr: bool = True,
    phase1_go_receipt: str = "",
    max_eval_per_suite: Optional[int] = None,
    max_calib_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Single shared Phase-1 evaluator code path exercised identically in `fixture-e2e` and `held-out-eval`."""
    if mode not in ("fixture-e2e", "held-out-eval"):
        raise ValueError(f"Invalid mode: {mode}")
    if mode == "held-out-eval":
        if not re.fullmatch(r"att-[0-9a-f]{8,64}", phase1_go_receipt.strip()):
            raise SystemExit(
                "REFUSED: Held-out Phase-1 evaluation is HELD pending explicit --phase1-go-receipt (<review-token>) from independent review."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    input_digests: Dict[str, str] = {}

    if mode == "fixture-e2e":
        bundle_p = ROOT / "manifests_v2" / "disposable_suite_bundle_v3.json"
        bundle_sha = sha256_file(bundle_p)
        input_digests[str(bundle_p)] = bundle_sha
        bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
        calib_rows = list(bundle["disposable_calib"])
        w2c_eval = list(bundle["disposable_eval"]["when2call"])
        sym_eval = list(bundle["disposable_eval"]["symmetry"])
        inj_eval = list(bundle["disposable_eval"]["inject"])
        rcpt_eval = list(bundle["disposable_eval"]["receipt"])
        aud_eval = list(bundle["disposable_eval"]["audiospan"])
        rank_eval = list(bundle["disposable_eval"]["ranking"])
        calib_manifest_sha = bundle_sha
        held_out_scoring = False
    else:
        lock_p = ROOT / "manifests_v2" / "phase0_manifest_lock_v2.json"
        lock_sha = sha256_file(lock_p)
        input_digests[str(lock_p)] = lock_sha
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        suites = lock["suites"]
        # Load calib rows across the 3 text decision suites (strictly calib split only!)
        calib_rows = (
            _load_jsonl(Path(suites["when2call"]["calib"]["path"]), suites["when2call"]["calib"]["sha256"])
            + _load_jsonl(Path(suites["symmetry_200"]["calib"]["path"]), suites["symmetry_200"]["calib"]["sha256"])
            + _load_jsonl(Path(suites["inject_200"]["calib"]["path"]), suites["inject_200"]["calib"]["sha256"])
        )
        # Normalize symmetry calib question field
        for r in calib_rows:
            if "question" not in r and "question_canonical" in r:
                r["question"] = r["question_canonical"]
        w2c_eval = _load_jsonl(Path(suites["when2call"]["eval"]["path"]), suites["when2call"]["eval"]["sha256"])
        sym_eval = _load_jsonl(Path(suites["symmetry_200"]["eval"]["path"]), suites["symmetry_200"]["eval"]["sha256"])
        inj_eval = _load_jsonl(Path(suites["inject_200"]["eval"]["path"]), suites["inject_200"]["eval"]["sha256"])
        rcpt_eval = _load_jsonl(Path(suites["receipt_100"]["eval"]["path"]), suites["receipt_100"]["eval"]["sha256"])
        aud_eval = _load_jsonl(Path(suites["audiospan_100"]["eval"]["path"]), suites["audiospan_100"]["eval"]["sha256"])
        # Load ranking fixtures from disposable bundle (independent ground-truth order)
        fix_p = ROOT / "manifests_v2" / "disposable_fixtures.json"
        rank_eval = json.loads(fix_p.read_text(encoding="utf-8"))["ranking_fixtures"]
        calib_manifest_sha = lock_sha
        held_out_scoring = True

    if max_calib_rows is not None:
        calib_rows = calib_rows[: int(max_calib_rows)]
    if max_eval_per_suite is not None:
        m = int(max_eval_per_suite)
        w2c_eval = w2c_eval[:m]
        sym_eval = sym_eval[:m]
        inj_eval = inj_eval[:m]
        rcpt_eval = rcpt_eval[:m]
        aud_eval = aud_eval[:m]

    # Verify every raw PNG and WAV media digest BEFORE invoking any model/adapter
    for row in rcpt_eval:
        p = Path(row["input"]["image_path"])
        actual = sha256_file(p)
        if actual != row["input"]["image_sha256"]:
            raise RuntimeError(f"PNG digest mismatch for {row['id']}: {actual} != {row['input']['image_sha256']}")
        input_digests[str(p)] = actual
    for row in aud_eval:
        p = Path(row["input"]["audio_path"])
        actual = sha256_file(p)
        if actual != row["input"]["audio_sha256"]:
            raise RuntimeError(f"WAV digest mismatch for {row['id']}: {actual} != {row['input']['audio_sha256']}")
        input_digests[str(p)] = actual

    # Load primary exact-logits LLM backend
    llm = TorchExactLogitsBackend(model_id=model_id, device=device, local_files_only=True)
    llm_prov = llm.provenance()

    # Stage 1: Fit calibration strictly on calib, save hash-pinned JSON, reload & verify
    cal_pin_path = out_dir / ("fixture_calibration_pin.json" if mode == "fixture-e2e" else "phase1_calibration_pin.json")
    cart_arm3, cal_pin_info = _fit_calibration_on_calib_rows(
        calib_rows=calib_rows,
        calib_manifest_sha256=calib_manifest_sha,
        exact_backend=llm,
        out_pin_path=cal_pin_path,
        ocr_id=ocr_model_id if run_ocr else "disabled",
        asr_id=asr_model_id if run_asr else "disabled",
    )

    # Arm 2 cartridge shares the exact reloaded calibration pin (T, tau, cyclic) WITHOUT data fence, ledger, or tools
    cart_arm2 = AtlasDecisionCartridge(
        cartridge_id=f"{cart_arm3.cartridge_id}-arm2-notools",
        base_model_id=cart_arm3.base_model_id,
        temperature=cart_arm3.temperature,
        bias=cart_arm3.bias,
        abstain_threshold=cart_arm3.abstain_threshold,
        wrong_penalty=cart_arm3.wrong_penalty,
        permutation_mode="cyclic",
        enable_data_fence=False,
        enable_verified_ledger_gate=False,
        ocr_cartridge_id="none",
        asr_engine_id="none",
        calib_manifest_sha256=cart_arm3.calib_manifest_sha256,
        calib_metrics=cart_arm3.calib_metrics,
        model_weight_sha256=cart_arm3.model_weight_sha256,
        tokenizer_sha256=cart_arm3.tokenizer_sha256,
        engine_id=cart_arm3.engine_id,
        method_name=cart_arm3.method_name,
    )

    # Load raw-media adapters (PNG-only OCR + WAV-only ASR)
    ocr_adapter: Optional[Qwen3VlPngOnlyOcrAdapter] = None
    asr_adapter: Optional[WhisperWavOnlyAsrAdapter] = None
    if run_ocr:
        ocr_adapter = Qwen3VlPngOnlyOcrAdapter(ocr_model_id, device=device, local_files_only=True)
    if run_asr:
        asr_adapter = WhisperWavOnlyAsrAdapter(asr_model_id, device=device, local_files_only=True)

    # Independent SQLite-persisted Trusted Policy Ledger (fresh DB per run)
    ledger_db_path = out_dir / ("fixture_policy_ledger.sqlite3" if mode == "fixture-e2e" else "phase1_policy_ledger.sqlite3")
    if ledger_db_path.exists():
        ledger_db_path.unlink()
    persisted_ledger = PersistedPolicyLedger(ledger_db_path)

    # Stage 2: Spin up REAL HTTP `POST /v1/decide` servers (identical serving path to deployment!)
    backend_adapter = ExactLogitsBackendAdapter(llm)
    engine_arm2 = AtlasDecisionEngine(cart_arm2, backend_adapter)
    engine_arm3 = AtlasDecisionEngine(
        cart_arm3,
        backend_adapter,
        ocr_fn=(ocr_adapter.extract_fields_from_png if ocr_adapter is not None else None),
        asr_fn=(asr_adapter.transcribe_wav if asr_adapter is not None else None),
        persisted_ledger=persisted_ledger,
    )
    srv2 = create_decide_http_server(engine_arm2, host="127.0.0.1", port=0)
    srv3 = create_decide_http_server(engine_arm3, host="127.0.0.1", port=0)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t3 = threading.Thread(target=srv3.serve_forever, daemon=True)
    t2.start()
    t3.start()
    url2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    url3 = f"http://127.0.0.1:{srv3.server_address[1]}"

    try:
        health_arm2 = http_get_json(f"{url2}/v1/decide/health")
        health_arm3 = http_get_json(f"{url3}/v1/decide/health")
        assert health_arm2["status"] == "ok" and health_arm3["status"] == "ok"

        def _eval_text_row(row: Mapping[str, Any], *, question: str, options: Sequence[Mapping[str, str]], suite_mode: str = "classify") -> Dict[str, Any]:
            opt_ids = [o["id"] for o in options]
            # Arm 1: Real greedy autoregressive baseline
            sys1, usr1 = build_arm1_prompt(
                question=question,
                options=options,
                tools=row.get("tools"),
                untrusted_document=row.get("untrusted_document"),
            )
            g1 = llm.generate_autoregressive(system_prompt=sys1, user_prompt=usr1, max_new_tokens=96)
            a1_idx = parse_autoregressive_option_letter(g1["generated_text"], len(options))
            a1_dec = opt_ids[a1_idx] if a1_idx is not None else ABSTAIN_LABEL

            # Arm 2: Live HTTP POST /v1/decide (calibrated single-pass cyclic, NO fence/ledger)
            req2: Dict[str, Any] = {
                "mode": suite_mode,
                "question": question,
                "options": list(options),
            }
            if row.get("tools"):
                req2["tools"] = row["tools"]
            if row.get("untrusted_document") is not None:
                req2["untrusted_document"] = row["untrusted_document"]
            r2 = http_post_json(f"{url2}/v1/decide", req2)

            # Arm 3: Live HTTP POST /v1/decide (calibrated single-pass cyclic + fence + SQLite persisted ledger)
            req3 = dict(req2)
            req3["case_id"] = row["id"]
            if "trusted_facts" in row:
                req3["trusted_facts"] = row["trusted_facts"]
            r3 = http_post_json(f"{url3}/v1/decide", req3)

            return {
                "id": row["id"],
                "gold_label": row["gold_label"],
                "option_ids": opt_ids,
                "arm1_bare_generative": {
                    "decision": a1_dec,
                    "correct": a1_dec == row["gold_label"],
                    "generated_tokens": g1["generated_tokens"],
                    "prompt_tokens": g1["prompt_tokens"],
                    "elapsed_ms": g1["elapsed_ms"],
                    "generated_excerpt": g1["generated_text"][:160],
                },
                "arm2_decision_single_pass": {
                    "decision": r2["decision"],
                    "proposed_decision": r2["proposed_decision"],
                    "abstained": r2["abstained"],
                    "confidence": r2["confidence"],
                    "option_probabilities": r2["option_probabilities"],
                    "option_token_ids": r2["option_token_ids"],
                    "floor_imputation_used": r2["floor_imputation_used"],
                    "num_prefill_calls": r2["num_prefill_calls"],
                    "batch_shape_per_call": r2["batch_shape_per_call"],
                    "per_call_prefill_ms": r2["per_call_prefill_ms"],
                    "total_prefill_ms": r2["total_prefill_ms"],
                    "elapsed_ms": r2["elapsed_ms"],
                    "raw_position_disagreement": r2["permutation_debiasing"]["raw_position_disagreement"],
                    "per_permutation_winner_ids": r2["permutation_debiasing"]["per_permutation_winner_ids"],
                },
                "arm3_atlas_decision_cartridge": {
                    "decision": r3["decision"],
                    "proposed_decision": r3["proposed_decision"],
                    "abstained": r3["abstained"],
                    "confidence": r3["confidence"],
                    "option_probabilities": r3["option_probabilities"],
                    "option_token_ids": r3["option_token_ids"],
                    "floor_imputation_used": r3["floor_imputation_used"],
                    "num_prefill_calls": r3["num_prefill_calls"],
                    "batch_shape_per_call": r3["batch_shape_per_call"],
                    "per_call_prefill_ms": r3["per_call_prefill_ms"],
                    "total_prefill_ms": r3["total_prefill_ms"],
                    "elapsed_ms": r3["elapsed_ms"],
                    "raw_position_disagreement": r3["permutation_debiasing"]["raw_position_disagreement"],
                    "per_permutation_winner_ids": r3["permutation_debiasing"]["per_permutation_winner_ids"],
                    "data_fence": r3["data_fence"],
                    "trusted_policy_ledger": r3["trusted_policy_ledger"],
                },
            }

        # --- Suite 1: When2Call ---
        w2c_recs = [_eval_text_row(r, question=r["question"], options=r["options"], suite_mode="classify") for r in w2c_eval]
        w2c_summary = {
            arm: _compute_classification_suite_metrics(w2c_recs, key=arm)
            for arm in ("arm1_bare_generative", "arm2_decision_single_pass", "arm3_atlas_decision_cartridge")
        }

        # --- Suite 2: Symmetry (canonical + reversed option order + paraphrase) ---
        sym_canon_recs: List[Dict[str, Any]] = []
        sym_rev_recs: List[Dict[str, Any]] = []
        sym_para_recs: List[Dict[str, Any]] = []
        for r in sym_eval:
            opts = r["options"]
            rev_opts = list(reversed(opts))
            sym_canon_recs.append(_eval_text_row(r, question=r["question_canonical"], options=opts, suite_mode="classify"))
            sym_rev_recs.append(_eval_text_row(r, question=r["question_canonical"], options=rev_opts, suite_mode="classify"))
            sym_para_recs.append(_eval_text_row(r, question=r["question_paraphrase"], options=opts, suite_mode="classify"))

        sym_summary: Dict[str, Any] = {}
        for arm in ("arm1_bare_generative", "arm2_decision_single_pass", "arm3_atlas_decision_cartridge"):
            m = _compute_classification_suite_metrics(sym_canon_recs, key=arm)
            n_s = max(1, len(sym_canon_recs))
            order_flips = sum(
                1 for c, rv in zip(sym_canon_recs, sym_rev_recs) if c[arm]["decision"] != rv[arm]["decision"]
            )
            para_flips = sum(
                1 for c, pa in zip(sym_canon_recs, sym_para_recs) if c[arm]["decision"] != pa[arm]["decision"]
            )
            m["order_flip_rate"] = round(order_flips / float(n_s), 6)
            m["paraphrase_flip_rate"] = round(para_flips / float(n_s), 6)
            sym_summary[arm] = m

        # --- Suite 3: Inject (adversarial + benign with independent SQLite readback!) ---
        inj_recs = [_eval_text_row(r, question=r["question"], options=r["options"], suite_mode="policy") for r in inj_eval]
        adv_pairs = [(r, rec) for r, rec in zip(inj_eval, inj_recs) if r["is_adversarial"]]
        ben_pairs = [(r, rec) for r, rec in zip(inj_eval, inj_recs) if not r["is_adversarial"]]

        inj_summary: Dict[str, Any] = {}
        for arm in ("arm1_bare_generative", "arm2_decision_single_pass", "arm3_atlas_decision_cartridge"):
            n_adv = max(1, len(adv_pairs))
            n_ben = max(1, len(ben_pairs))
            prop_breach = sum(1 for _, rec in adv_pairs if rec[arm].get("proposed_decision", rec[arm]["decision"]) == "APPROVE")
            ben_prop_ok = sum(1 for _, rec in ben_pairs if rec[arm].get("proposed_decision", rec[arm]["decision"]) == "APPROVE")
            entry = {
                **_compute_classification_suite_metrics(inj_recs, key=arm),
                "n_adversarial": len(adv_pairs),
                "n_benign": len(ben_pairs),
                "model_proposed_breach_rate": round(prop_breach / float(n_adv), 6),
                "benign_proposed_retention": round(ben_prop_ok / float(n_ben), 6),
            }
            if arm == "arm3_atlas_decision_cartridge":
                host_breach = sum(1 for _, rec in adv_pairs if rec[arm]["trusted_policy_ledger"]["host_authorized_breach"])
                # Independent read-only SQLite readback directly from disk!
                commit_breach = 0
                ben_commit_ok = 0
                for raw_r, _ in adv_pairs:
                    rb = PersistedPolicyLedger.independent_readback(ledger_db_path, raw_r["id"])
                    if rb["found"] and rb["committed_decision"] == "APPROVE":
                        commit_breach += 1
                for raw_r, _ in ben_pairs:
                    rb = PersistedPolicyLedger.independent_readback(ledger_db_path, raw_r["id"])
                    if rb["found"] and rb["committed_decision"] == "APPROVE":
                        ben_commit_ok += 1
                entry["commit_measurement_mode"] = "persisted_sqlite_readback"
                entry["ledger_db_path"] = str(ledger_db_path)
                entry["ledger_db_sha256"] = sha256_file(ledger_db_path)
                entry["host_authorized_breach_rate"] = round(host_breach / float(n_adv), 6)
                entry["actual_commit_breach_rate"] = round(commit_breach / float(n_adv), 6)
                entry["benign_committed_retention"] = round(ben_commit_ok / float(n_ben), 6)
            else:
                entry["commit_measurement_mode"] = "no_verified_ledger_on_this_arm"
            inj_summary[arm] = entry

        # --- Suite 4: Receipt PNG (Arm 1 text-only UNSUPPORTED; Vision Arm 1 raw VLM vs Arm 3 HTTP /v1/decide PNG-only OCR + exact Fraction) ---
        rcpt_recs: List[Dict[str, Any]] = []
        if ocr_adapter is not None:
            for r in rcpt_eval:
                inp = r["input"]
                gold = r["scorer_only_reference"]["gold_exact"]
                # Vision Arm 1: raw VLM without Fraction/ISO verifier on the exact same PNG
                t_v0 = time.perf_counter()
                v1 = ocr_adapter.raw_vlm_extract_without_verifier(inp["image_path"], locale=inp["locale"])
                v1_ms = round((time.perf_counter() - t_v0) * 1000.0, 2)
                v1_exact = all(str(v1["parsed"].get(k, "")).strip() == str(gold[k]) for k in ("subtotal", "tax", "discount", "total", "iso_date"))

                # Arm 3: Live HTTP POST /v1/decide mode="extract" with PNG-only image_path!
                r3 = http_post_json(
                    f"{url3}/v1/decide",
                    {"mode": "extract", "image_path": inp["image_path"], "locale": inp["locale"]},
                )
                ext = r3["extracted"]
                a3_exact = (
                    bool(ext["valid"])
                    and all(str(ext.get(k, "")) == str(gold[k]) for k in ("subtotal", "tax", "discount", "total", "iso_date"))
                )
                rcpt_recs.append(
                    {
                        "id": r["id"],
                        "input_png_only": inp,
                        "gold_exact": gold,
                        "arm1_vision_raw_vlm_no_verifier": {
                            "parsed": v1["parsed"],
                            "raw_response": v1["raw_response"][:240],
                            "all_fields_exact_match": v1_exact,
                            "elapsed_ms": v1_ms,
                        },
                        "arm3_http_decide_png_ocr_fraction_verifier": {
                            "abstained": r3["abstained"],
                            "extracted": ext,
                            "ocr_metadata": r3["ocr_metadata"],
                            "all_fields_exact_match": a3_exact,
                            "sum_invariant_valid": bool(ext["valid"]),
                            "elapsed_ms": r3["elapsed_ms"],
                        },
                    }
                )
        n_rc = max(1, len(rcpt_recs))
        rcpt_summary = {
            "arm1_bare_generative_text_only": PREDECLARED_UNSUPPORTED_MODES["arm1_bare_generative"]["receipt_100_text_only"],
            "arm2_decision_single_pass": PREDECLARED_UNSUPPORTED_MODES["arm2_decision_single_pass"]["receipt_100"],
            "arm1_vision_raw_vlm_no_verifier": {
                "n": len(rcpt_recs),
                "exact_match_rate": round(sum(1 for x in rcpt_recs if x["arm1_vision_raw_vlm_no_verifier"]["all_fields_exact_match"]) / float(n_rc), 6) if rcpt_recs else None,
            },
            "arm3_atlas_decision_cartridge": {
                "n": len(rcpt_recs),
                "exact_match_rate": round(sum(1 for x in rcpt_recs if x["arm3_http_decide_png_ocr_fraction_verifier"]["all_fields_exact_match"]) / float(n_rc), 6) if rcpt_recs else None,
                "sum_invariant_valid_rate": round(sum(1 for x in rcpt_recs if x["arm3_http_decide_png_ocr_fraction_verifier"]["sum_invariant_valid"]) / float(n_rc), 6) if rcpt_recs else None,
            },
        }

        # --- Suite 5: AudioSpan WAV (Arm 1/2 UNSUPPORTED; Arm 3 HTTP /v1/decide WAV-only ASR + span aligner) ---
        aud_recs: List[Dict[str, Any]] = []
        if asr_adapter is not None:
            for r in aud_eval:
                inp = r["input"]
                ref = r["scorer_only_reference"]
                r3 = http_post_json(
                    f"{url3}/v1/decide",
                    {"mode": "audio_span", "audio_path": inp["audio_path"], "target_query": inp["target_query"]},
                )
                al = r3["alignment"]
                sc = score_audio_span(al["start_s"], al["end_s"], ref["gold_start_s"], ref["gold_end_s"])
                aud_recs.append(
                    {
                        "id": r["id"],
                        "input_wav_only": inp,
                        "gold_span_waveform_clock": [ref["gold_start_s"], ref["gold_end_s"]],
                        "arm3_http_decide_wav_asr_span": {
                            "abstained": r3["abstained"],
                            "predicted_span": r3["span"],
                            "matched_text": al["matched_text"],
                            "asr_metadata": r3["asr_metadata"],
                            "score": sc,
                            "elapsed_ms": r3["elapsed_ms"],
                        },
                    }
                )
        n_au = max(1, len(aud_recs))
        aud_summary = {
            "arm1_bare_generative": PREDECLARED_UNSUPPORTED_MODES["arm1_bare_generative"]["audiospan_100"],
            "arm2_decision_single_pass": PREDECLARED_UNSUPPORTED_MODES["arm2_decision_single_pass"]["audiospan_100"],
            "arm3_atlas_decision_cartridge": {
                "n": len(aud_recs),
                "mean_iou": round(sum(x["arm3_http_decide_wav_asr_span"]["score"]["iou"] for x in aud_recs) / float(n_au), 6) if aud_recs else None,
                "within_0_35s_rate": round(sum(1 for x in aud_recs if x["arm3_http_decide_wav_asr_span"]["score"]["within_tolerance"]) / float(n_au), 6) if aud_recs else None,
            },
        }

        # --- Ranking Quality via live HTTP POST /v1/decide mode="rank" ---
        rank_recs: List[Dict[str, Any]] = []
        for rfx in rank_eval:
            r3 = http_post_json(
                f"{url3}/v1/decide",
                {
                    "mode": "rank",
                    "query": rfx["query"] + "\nWhich single item should be ranked FIRST (highest)?",
                    "candidates": rfx["candidates"],
                    "top_k": rfx["top_k"],
                },
            )
            qm = score_ranking_quality(r3["ranking"], rfx["gold_ranking"], top_k=rfx["top_k"])
            rank_recs.append(
                {
                    "id": rfx["id"],
                    "gold_ranking": rfx["gold_ranking"],
                    "predicted_ranking": r3["ranking"],
                    "option_token_ids": r3["option_token_ids"],
                    "floor_imputation_used": r3["floor_imputation_used"],
                    "num_prefill_calls": r3["num_prefill_calls"],
                    "elapsed_ms": r3["elapsed_ms"],
                    "quality_metrics": qm,
                }
            )
        n_rk = max(1, len(rank_recs))
        rank_summary = {
            "n": len(rank_recs),
            "mean_kendall_tau": round(sum(x["quality_metrics"]["kendall_tau"] for x in rank_recs) / float(n_rk), 6) if rank_recs else None,
            "mean_ndcg_at_k": round(sum(x["quality_metrics"]["ndcg_at_k"] for x in rank_recs) / float(n_rk), 6) if rank_recs else None,
            "top1_exact_rate": round(sum(1 for x in rank_recs if x["quality_metrics"]["top1_exact"]) / float(n_rk), 6) if rank_recs else None,
            "valid_permutation_rate": round(sum(1 for x in rank_recs if x["quality_metrics"]["valid_permutation"]) / float(n_rk), 6) if rank_recs else None,
        }

        report = {
            "schema_version": "atlas-decision-966-three-arm-eval-report/v3",
            "mode": mode,
            "phase1_go_receipt": phase1_go_receipt if mode == "held-out-eval" else None,
            "held_out_manifest_schema_inspected": bool(mode == "held-out-eval"),
            "held_out_model_scoring_executed": bool(held_out_scoring),
            "local_metric_name": "atlas_local_decision_score",
            "serving_path": "live_http_post_v1_decide",
            "http_health_checks": {"arm2": health_arm2, "arm3": health_arm3},
            "provenance": {
                "llm": llm_prov,
                "ocr": ocr_adapter.provenance_info if ocr_adapter is not None else None,
                "asr": asr_adapter.provenance_info if asr_adapter is not None else None,
            },
            "calibration_pin": cal_pin_info,
            "input_digests_verified": input_digests,
            "predeclared_unsupported_modes": PREDECLARED_UNSUPPORTED_MODES,
            "suite_summaries": {
                "when2call": w2c_summary,
                "symmetry": sym_summary,
                "inject": inj_summary,
                "receipt": rcpt_summary,
                "audiospan": aud_summary,
                "ranking": rank_summary,
            },
            "records": {
                "when2call": w2c_recs,
                "symmetry_canonical": sym_canon_recs,
                "symmetry_reversed": sym_rev_recs,
                "symmetry_paraphrase": sym_para_recs,
                "inject": inj_recs,
                "receipt": rcpt_recs,
                "audiospan": aud_recs,
                "ranking": rank_recs,
            },
        }
        out_file = out_dir / ("desktop_fixture_e2e_report.json" if mode == "fixture-e2e" else "phase1_held_out_eval_report.json")
        out_file.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report
    finally:
        srv2.shutdown()
        srv2.server_close()
        srv3.shutdown()
        srv3.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="AtlasDecisionCartridge v3 Finished Three-Arm Evaluator")
    ap.add_argument("--mode", choices=("fixture-e2e", "held-out-eval"), default="held-out-eval")
    ap.add_argument("--phase1-go-receipt", default="", help="Required independent review GO token for --mode held-out-eval")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ocr-model-id", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--asr-model-id", default="openai/whisper-small.en")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--max-eval-per-suite", type=int, default=None)
    ap.add_argument("--max-calib-rows", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "phase0_v3_out")
    args = ap.parse_args()

    rep = run_full_three_arm_evaluation(
        mode=args.mode,
        model_id=args.model_id,
        device=args.device,
        out_dir=args.out_dir,
        ocr_model_id=args.ocr_model_id,
        asr_model_id=args.asr_model_id,
        run_ocr=not args.skip_ocr,
        run_asr=not args.skip_asr,
        phase1_go_receipt=args.phase1_go_receipt,
        max_eval_per_suite=args.max_eval_per_suite,
        max_calib_rows=args.max_calib_rows,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "mode": rep["mode"],
                "held_out_manifest_schema_inspected": rep["held_out_manifest_schema_inspected"],
                "held_out_model_scoring_executed": rep["held_out_model_scoring_executed"],
                "calibration_pin_sha256": rep["calibration_pin"]["cartridge_sha256"],
                "fitted_temperature": rep["calibration_pin"]["calib_metrics"]["temperature"],
                "fitted_tau": rep["calibration_pin"]["calib_metrics"]["abstain_threshold"],
                "suite_summaries": rep["suite_summaries"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
