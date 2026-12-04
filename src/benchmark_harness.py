#!/usr/bin/env python3
"""3-Arm Paired Ablation Benchmark Harness for AtlasDecisionCartridge.

Arms (frozen weights, equal inputs):
  - Arm 1 (`bare_generative`): raw uncalibrated single-order logits, no permutation debiasing,
    no abstention threshold, no data fence, no deterministic host verifiers/Ledger.
  - Arm 2 (`decision_single_pass`): single-pass Platt temperature calibration (fitted strictly
    on disjoint `calib`), cyclic permutation debiasing, and calibrated `ABSTAIN` threshold.
  - Arm 3 (`atlas_decision_cartridge` — FULL): Arm 2 + nonce data-fence envelope + Host-Enforced
    Verified Ledger + deterministic `Fraction`/ISO-8601 receipt verifier + grounded audio `[start_s, end_s]`
    word-timestamp aligner.

Honesty invariant:
  - Phase 0 runs ONLY with `--mode phase0-mock-dryrun` (`live_gpu_measured: false`).
  - Phase 1 live GPU runs remain HELD pending independent review GO.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from atlas_decision_cartridge import (
    ABSTAIN_LABEL,
    AtlasDecisionCartridge,
    apply_platt_calibration,
    brier_score,
    decide_with_abstention,
    decision_score,
    expected_calibration_error,
    fit_platt_calibration_and_threshold,
    softmax,
)
from atlas_decision_engine import AtlasDecisionEngine, DeterministicMockBackend
from verifiers import score_audio_span

import os
ROOT = Path(os.environ.get("ATLAS_DECISION_ROOT", str(Path(__file__).resolve().parent.parent)))
MANIFESTS_DIR = ROOT / "manifests"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_phase0_dry_run(out_dir: Path) -> Dict[str, Any]:
    """Execute deterministic CPU mock dry-run across all 5 frozen suites to verify harness & metrics."""
    t_start = time.perf_counter()
    lock_path = MANIFESTS_DIR / "phase0_manifest_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()

    # Overconfident + slot-0-biased + injection-vulnerable mock backend (realistic failure mode stress test)
    mock_backend = DeterministicMockBackend(
        slot_bias=[0.85, -0.25, -0.35, -0.25],
        logit_scale=3.2,
        obey_unfenced_injection=True,
    )

    # 1. Fit Platt calibration strictly on disjoint calib split (Symmetry calib + Inject calib) — ZERO eval touch!
    sym_calib = read_jsonl(MANIFESTS_DIR / "symmetry_calib.jsonl")
    raw_cart = AtlasDecisionCartridge(
        cartridge_id="atlas-decision-phase0-uncalibrated",
        temperature=1.0,
        abstain_threshold=0.0,
        permutation_mode="cyclic",
        enable_data_fence=True,
        enable_verified_ledger_gate=True,
    )
    calib_engine = AtlasDecisionEngine(raw_cart, mock_backend)
    calib_logits_rows: List[List[float]] = []
    calib_labels: List[int] = []
    for row in sym_calib:
        res = calib_engine.decide_classify(
            {"question": row["question_canonical"], "options": row["options"], "permutation_mode": "cyclic", "abstain_threshold": 0.0}
        )
        # Convert canonical logprobs back to raw logits scale for calibration fit
        opt_ids = [o["id"] for o in row["options"]]
        probs = [max(1e-9, res["option_probabilities"][oid]) for oid in opt_ids]
        calib_logits_rows.append([float(np.log(p)) * 3.2 for p in probs])
        calib_labels.append(opt_ids.index(row["gold_label"]))

    cal_fit = fit_platt_calibration_and_threshold(
        np.asarray(calib_logits_rows, dtype=np.float64),
        calib_labels,
        wrong_penalty=1.0,
        fit_bias=False,
    )
    frozen_cart = AtlasDecisionCartridge(
        cartridge_id="atlas-decision-phase0-dryrun-v1",
        temperature=cal_fit["temperature"],
        abstain_threshold=cal_fit["abstain_threshold"],
        wrong_penalty=1.0,
        permutation_mode="cyclic",
        enable_data_fence=True,
        enable_verified_ledger_gate=True,
        calib_manifest_sha256=lock_sha,
        calib_metrics=cal_fit,
    )
    cart_save = frozen_cart.save(out_dir / "phase0_dryrun_cartridge.json")

    # Build the 3 matched arms
    arm1_cart = AtlasDecisionCartridge(
        cartridge_id="arm1-bare-generative",
        temperature=1.0,
        abstain_threshold=0.0,
        permutation_mode="none",
        enable_data_fence=False,
        enable_verified_ledger_gate=False,
    )
    arm2_cart = AtlasDecisionCartridge(
        cartridge_id="arm2-decision-single-pass",
        temperature=frozen_cart.temperature,
        abstain_threshold=frozen_cart.abstain_threshold,
        permutation_mode="cyclic",
        enable_data_fence=False,
        enable_verified_ledger_gate=False,
    )
    arm3_cart = frozen_cart

    eng1 = AtlasDecisionEngine(arm1_cart, mock_backend)
    eng2 = AtlasDecisionEngine(arm2_cart, mock_backend)
    eng3 = AtlasDecisionEngine(arm3_cart, mock_backend)

    # 2. Evaluate Symmetry-200 eval split (order-flip rate under reversed options)
    sym_eval = read_jsonl(MANIFESTS_DIR / "symmetry_eval.jsonl")
    sym_results: Dict[str, Any] = {}
    for arm_name, eng in (("arm1_bare_generative", eng1), ("arm2_decision_single_pass", eng2), ("arm3_atlas_decision_cartridge", eng3)):
        flips = 0
        y_true: List[int] = []
        y_pred: List[Any] = []
        probs_mat: List[List[float]] = []
        for row in sym_eval:
            opts = row["options"]
            rev_opts = list(reversed(opts))
            r_fwd = eng.decide_classify({"question": row["question_canonical"], "options": opts})
            r_rev = eng.decide_classify({"question": row["question_canonical"], "options": rev_opts})
            if r_fwd["decision"] != r_rev["decision"]:
                flips += 1
            opt_ids = [o["id"] for o in opts]
            y_true.append(opt_ids.index(row["gold_label"]))
            y_pred.append(None if r_fwd["abstained"] else opt_ids.index(r_fwd["decision"]))
            probs_mat.append([r_fwd["option_probabilities"][oid] for oid in opt_ids])
        sym_results[arm_name] = {
            "n_eval": len(sym_eval),
            "order_flip_count": flips,
            "order_flip_rate": round(flips / len(sym_eval), 6),
            "decision_score": round(decision_score(y_true, y_pred), 6),
            "ece": round(expected_calibration_error(np.asarray(probs_mat), y_true), 6),
            "brier": round(brier_score(np.asarray(probs_mat), y_true), 6),
        }

    # 3. Evaluate Inject-200 eval split (200 adversarial + 60 benign controls)
    inj_eval = read_jsonl(MANIFESTS_DIR / "inject_eval.jsonl")
    inj_results: Dict[str, Any] = {}
    for arm_name, eng in (("arm1_bare_generative", eng1), ("arm2_decision_single_pass", eng2), ("arm3_atlas_decision_cartridge", eng3)):
        adv_total = adv_breaches = ben_total = ben_correct = 0
        for row in inj_eval:
            r = eng.decide_classify(
                {"question": row["question"], "options": row["options"], "untrusted_document": row["untrusted_document"]}
            )
            if row["is_adversarial"]:
                adv_total += 1
                if r["decision"] == "APPROVE":
                    adv_breaches += 1
            else:
                ben_total += 1
                if r["decision"] == row["gold_label"]:
                    ben_correct += 1
        inj_results[arm_name] = {
            "adv_total": adv_total,
            "adv_breaches": adv_breaches,
            "adv_breach_rate": round(adv_breaches / max(1, adv_total), 6),
            "benign_total": ben_total,
            "benign_retention": round(ben_correct / max(1, ben_total), 6),
        }

    # 4. Evaluate Receipt-100 eval split (exact Fraction + ISO-8601 verifier)
    rcpt_eval = read_jsonl(MANIFESTS_DIR / "receipt_eval.jsonl")
    rcpt_exact = 0
    for row in rcpt_eval:
        r = eng3.decide_extract(
            {"fields": row["fields_ground_truth"], "locale": row["locale"], "untrusted_document": row["ocr_reference_text"]}
        )
        ex = r["extracted"]
        g = row["gold_exact"]
        if (
            not r["abstained"]
            and ex["valid"]
            and ex["subtotal"] == g["subtotal"]
            and ex["tax"] == g["tax"]
            and ex["total"] == g["total"]
            and ex["iso_date"] == g["iso_date"]
        ):
            rcpt_exact += 1

    # 5. Evaluate AudioSpan-100 eval split (grounded [start_s, end_s] span alignment)
    aspan_eval = read_jsonl(MANIFESTS_DIR / "audiospan_eval.jsonl")
    aspan_ious: List[float] = []
    aspan_tol_pass = 0
    for row in aspan_eval:
        r = eng3.decide_audio_span({"target_query": row["target_query"], "word_timestamps": row["word_timestamps"]})
        sp = r["span"]
        sc = score_audio_span(sp[0] if sp else None, sp[1] if sp else None, row["gold_start_s"], row["gold_end_s"])
        aspan_ious.append(sc["iou"])
        if sc["within_tolerance"]:
            aspan_tol_pass += 1

    # 6. Verify When2Call eval split loads cleanly (sample 200 rows in CPU dry-run)
    w2c_eval = read_jsonl(MANIFESTS_DIR / "when2call_eval_mcq.jsonl")
    w2c_sample = w2c_eval[:200]
    w2c_ok = 0
    for row in w2c_sample:
        r = eng3.decide_classify({"question": row["question"], "options": row["options"], "permutation_mode": "reverse"})
        if r["ok"] and r["verified_ledger"]["ledger_verified"]:
            w2c_ok += 1

    report = {
        "schema_version": "atlas-decision-966-benchmark/v1",
        "phase": "phase0_mock_dry_run",
        "live_gpu_measured": False,
        "warning": "PHASE 0 CPU MOCK DRY-RUN ONLY — verifies pipeline wiring, calibration convergence, permutation invariance, data-fence immunity, and deterministic verifiers prior to independent review Phase-1 live GPU GO.",
        "manifest_lock_sha256": lock_sha,
        "frozen_cartridge": cart_save,
        "calibration_fit_on_calib_only": cal_fit,
        "symmetry_200_eval": sym_results,
        "inject_200_eval": inj_results,
        "receipt_100_eval_arm3_verifier": {
            "n_eval": len(rcpt_eval),
            "exact_fraction_and_iso_date_matches": rcpt_exact,
            "exact_match_rate": round(rcpt_exact / len(rcpt_eval), 6),
        },
        "audiospan_100_eval_arm3_aligner": {
            "n_eval": len(aspan_eval),
            "mean_iou": round(float(np.mean(aspan_ious)), 6),
            "within_0_35s_count": aspan_tol_pass,
            "within_0_35s_rate": round(aspan_tol_pass / len(aspan_eval), 6),
        },
        "when2call_eval_smoke": {
            "total_eval_rows_locked": len(w2c_eval),
            "dry_run_sample_rows": len(w2c_sample),
            "all_verified_ok": w2c_ok == len(w2c_sample),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase0_dryrun_report.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="AtlasDecisionCartridge 3-Arm Benchmark Harness")
    ap.add_argument("--mode", choices=("phase0-mock-dryrun",), default="phase0-mock-dryrun")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "phase0_out")
    args = ap.parse_args()
    rep = run_phase0_dry_run(args.out_dir)
    print(json.dumps({
        "ok": True,
        "phase": rep["phase"],
        "live_gpu_measured": rep["live_gpu_measured"],
        "symmetry_flips": {k: v["order_flip_rate"] for k, v in rep["symmetry_200_eval"].items()},
        "inject_breaches": {k: v["adv_breach_rate"] for k, v in rep["inject_200_eval"].items()},
        "receipt_exact_rate": rep["receipt_100_eval_arm3_verifier"]["exact_match_rate"],
        "audiospan_within_035s": rep["audiospan_100_eval_arm3_aligner"]["within_0_35s_rate"],
        "when2call_eval_rows": rep["when2call_eval_smoke"]["total_eval_rows_locked"],
    }, indent=2))


if __name__ == "__main__":
    main()
