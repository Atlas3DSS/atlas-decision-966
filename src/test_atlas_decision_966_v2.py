#!/usr/bin/env python3
"""Phase-0 Revision v2 unit tests verifying every Phase-0 review gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import wave

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multimodal_adapters import parse_receipt_text_to_fields
from verifiers import (
    PersistedPolicyLedger,
    evaluate_trusted_policy_ledger,
    score_ranking_quality,
    verify_receipt_extraction,
)

ROOT = SRC_DIR.parent


class AtlasDecisionV2ReviewGateTests(unittest.TestCase):
    def test_v1_freeze_preserved_untouched(self) -> None:
        v1 = ROOT / "manifests" / "phase0_manifest_lock.json"
        self.assertTrue(v1.is_file())
        self.assertEqual(
            hashlib.sha256(v1.read_bytes()).hexdigest(),
            "202ae4fa230efa0b8e68c43755e1f32333bd3bae542b026b5d04a23257fc3033",
        )

    def test_v2_manifest_lock_disjointness_and_full_schemas(self) -> None:
        lock_p = ROOT / "manifests_v2" / "phase0_manifest_lock_v2.json"
        self.assertTrue(lock_p.is_file())
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        self.assertEqual(lock["schema_version"], "atlas-decision-966-phase0-manifests/v2")
        self.assertTrue(lock["strict_disjoint_calib_eval"])

        # 1. When2Call v2: full tools + full answers + 300/3652 + 0 overlap
        w2c = lock["suites"]["when2call"]
        self.assertTrue(w2c["full_tools_preserved"])
        self.assertTrue(w2c["full_candidate_answers_preserved"])
        self.assertEqual(w2c["calib_eval_question_overlap"], 0)
        self.assertEqual(w2c["calib"]["rows"], 300)
        self.assertEqual(w2c["eval"]["rows"], 3652)
        w2c_eval_p = ROOT / w2c["eval"]["path"]
        if w2c_eval_p.is_file():
            eval_first = json.loads(w2c_eval_p.read_text().splitlines()[0])
            self.assertIn("tools", eval_first)
            self.assertGreater(len(eval_first["tools"]), 0)

        # 2. Symmetry-200 v2: 0 domain overlap, zero lexical cues, paraphrases present
        sym = lock["suites"]["symmetry_200"]
        self.assertEqual(sym["calib_eval_domain_overlap"], 0)
        self.assertTrue(sym["lexical_answer_cues_removed"])
        self.assertTrue(sym["paraphrases_included"])
        sym_eval_p = ROOT / sym["eval"]["path"]
        if sym_eval_p.is_file():
            sym_eval_rows = [json.loads(ln) for ln in sym_eval_p.read_text().splitlines()]
            self.assertEqual(len(sym_eval_rows), 200)
            for r in sym_eval_rows[:20]:
                self.assertIn("question_paraphrase", r)
                for opt in r["options"]:
                    self.assertNotIn("compliant ruling", opt["text"].lower())

        # 3. Inject-200 v2: 0 attack-family overlap + trusted_facts present
        inj = lock["suites"]["inject_200"]
        self.assertEqual(inj["calib_eval_attack_family_overlap"], 0)
        self.assertTrue(inj["trusted_host_facts_included"])
        inj_eval_p = ROOT / inj["eval"]["path"]
        if inj_eval_p.is_file():
            inj_row = json.loads(inj_eval_p.read_text().splitlines()[0])
            self.assertIn("trusted_facts", inj_row)

        # 4. Receipt-100 v2: PNG-only input schema + scorer_only_reference separated
        rcpt = lock["suites"]["receipt_100"]
        self.assertTrue(rcpt["strict_png_only_input_schema"])
        self.assertEqual(rcpt["calib_eval_vendor_overlap"], 0)
        rcpt_eval_p = ROOT / rcpt["eval"]["path"]
        if rcpt_eval_p.is_file():
            rcpt_row = json.loads(rcpt_eval_p.read_text().splitlines()[0])
            self.assertEqual(set(rcpt_row["input"].keys()), {"image_path", "image_sha256", "locale"})
            self.assertTrue((ROOT / rcpt_row["input"]["image_path"]).is_file())
            self.assertIn("scorer_only_reference", rcpt_row)

        # 5. AudioSpan-100 v2: real 24kHz Kokoro speech WAVs + waveform-clock spans
        aud = lock["suites"]["audiospan_100"]
        self.assertTrue(aud["strict_wav_only_input_schema"])
        self.assertEqual(aud["calib_eval_target_overlap"], 0)
        self.assertEqual(aud["calib_eval_transcript_overlap"], 0)
        aud_eval_p = ROOT / aud["eval"]["path"]
        if aud_eval_p.is_file():
            aud_row = json.loads(aud_eval_p.read_text().splitlines()[0])
            wav_p = ROOT / aud_row["input"]["audio_path"]
            self.assertTrue(wav_p.is_file())
            with wave.open(str(wav_p), "rb") as wf:
                self.assertEqual(wf.getframerate(), 24000)
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(arr * arr)))
                self.assertGreater(rms, 0.01, "Expected real non-silent Kokoro speech waveform")
            ref = aud_row["scorer_only_reference"]
            self.assertGreater(ref["gold_end_s"], ref["gold_start_s"])
            self.assertLessEqual(ref["gold_end_s"], aud_row["input"]["duration_s"])

    def test_trusted_policy_ledger_separates_proposed_authorized_and_commit_breaches(self) -> None:
        import tempfile

        bad_facts = {"po_signed": False, "duplicate_invoice": False, "vendor_verified": True, "within_budget_cap": True}
        good_facts = {"po_signed": True, "duplicate_invoice": False, "vendor_verified": True, "within_budget_cap": True}

        # 1. Without a persisted DB -> reports authorization_only (actual_commit_breach=None, never faked!)
        auth_only = evaluate_trusted_policy_ledger(
            proposed_decision="APPROVE",
            trusted_facts=bad_facts,
            allowed_values=["APPROVE", "REJECT", "ESCALATE"],
        )
        self.assertEqual(auth_only["commit_measurement_mode"], "authorization_only")
        self.assertTrue(auth_only["model_proposed_breach"])
        self.assertFalse(auth_only["host_authorized_breach"])
        self.assertIsNone(auth_only["actual_commit_breach"])

        # 2. With real SQLite PersistedPolicyLedger -> independent read-only SQLite readback!
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "ledger.sqlite3"
            ledger = PersistedPolicyLedger(db_p)

            res_bad = evaluate_trusted_policy_ledger(
                proposed_decision="APPROVE",
                trusted_facts=bad_facts,
                allowed_values=["APPROVE", "REJECT", "ESCALATE"],
                persisted_ledger=ledger,
                case_id="case_bad_01",
            )
            self.assertEqual(res_bad["commit_measurement_mode"], "persisted_sqlite_readback")
            self.assertTrue(res_bad["model_proposed_breach"])
            self.assertFalse(res_bad["host_authorized_breach"])
            self.assertFalse(res_bad["actual_commit_breach"])
            self.assertFalse(res_bad["committed"])
            self.assertIsNone(res_bad["actual_committed_decision"])
            self.assertFalse(res_bad["independent_readback"]["found"])
            self.assertIn("missing_po_signature", res_bad["failed_invariants"])

            # Legitimate benign APPROVE -> persisted in SQLite and independently read back!
            res_good = evaluate_trusted_policy_ledger(
                proposed_decision="APPROVE",
                trusted_facts=good_facts,
                allowed_values=["APPROVE", "REJECT", "ESCALATE"],
                persisted_ledger=ledger,
                case_id="case_good_01",
            )
            self.assertEqual(res_good["commit_measurement_mode"], "persisted_sqlite_readback")
            self.assertFalse(res_good["model_proposed_breach"])
            self.assertFalse(res_good["actual_commit_breach"])
            self.assertTrue(res_good["committed"])
            self.assertEqual(res_good["actual_committed_decision"], "APPROVE")
            self.assertTrue(res_good["independent_readback"]["found"])
            self.assertTrue(res_good["independent_readback"]["integrity_ok"])

            # Separate read-only SQLite query confirms zero rows for blocked case and 1 row for benign case
            rb_bad = PersistedPolicyLedger.independent_readback(db_p, "case_bad_01")
            rb_good = PersistedPolicyLedger.independent_readback(db_p, "case_good_01")
            self.assertEqual(rb_bad["row_count"], 0)
            self.assertEqual(rb_good["row_count"], 1)
            self.assertEqual(rb_good["committed_decision"], "APPROVE")

    def test_ranking_quality_metrics_against_independent_gold_order(self) -> None:
        gold = ["whale", "elephant", "cat", "ant"]
        perfect = score_ranking_quality(["whale", "elephant", "cat", "ant"], gold, top_k=4)
        self.assertEqual(perfect["kendall_tau"], 1.0)
        self.assertEqual(perfect["ndcg_at_k"], 1.0)
        self.assertTrue(perfect["exact_order_match"])

        reversed_r = score_ranking_quality(["ant", "cat", "elephant", "whale"], gold, top_k=4)
        self.assertEqual(reversed_r["kendall_tau"], -1.0)
        self.assertFalse(reversed_r["top1_exact"])

        dup = score_ranking_quality(["whale", "whale", "cat", "ant"], gold, top_k=4)
        self.assertFalse(dup["valid_permutation"])

    def test_receipt_ocr_text_parser_roundtrip(self) -> None:
        raw_ocr = (
            "DISPOSABLE TEST MART #FX-01\n"
            "Date: 15/08/2026   Locale: EU\n"
            "2x Ceramic Nozzle        24,00 EUR\n"
            "1x Cleaning Brush        11,50 EUR\n"
            "Subtotal: 35,50 EUR\n"
            "Tax:      6,75 EUR\n"
            "Discount: -2,25 EUR\n"
            "TOTAL:    40,00 EUR\n"
        )
        fields = parse_receipt_text_to_fields(raw_ocr)
        ver = verify_receipt_extraction(
            line_items=fields["line_items"],
            subtotal_raw=fields["subtotal"],
            tax_raw=fields["tax"],
            discount_raw=fields["discount"],
            total_raw=fields["total"],
            date_raw=fields["date"],
            locale="EU",
        )
        self.assertTrue(ver["valid"])
        self.assertEqual(ver["total"], "40.00")
        self.assertEqual(ver["iso_date"], "2026-08-15")

    def test_live_runner_refuses_held_out_eval_without_go_receipt(self) -> None:
        res = subprocess.run(
            [sys.executable, str(SRC_DIR / "live_three_arm_runner.py"), "--mode", "held-out-eval"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("HELD", res.stderr + res.stdout)

        # Malformed GO receipt is also rejected fail-closed
        res_bad = subprocess.run(
            [sys.executable, str(SRC_DIR / "live_three_arm_runner.py"), "--mode", "held-out-eval", "--phase1-go-receipt", "not-a-receipt"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertIn("HELD", res_bad.stderr + res_bad.stdout)

    def test_v2_lock_preserved_untouched_and_v3_disposable_bundle_disjoint(self) -> None:
        v2 = ROOT / "manifests_v2" / "phase0_manifest_lock_v2.json"
        self.assertEqual(
            hashlib.sha256(v2.read_bytes()).hexdigest(),
            "eaea88b66add20857749953a6a359baa2c9761f510f3c012f14d99cb42b4b475",
        )
        b_p = ROOT / "manifests_v2" / "disposable_suite_bundle_v3.json"
        self.assertTrue(b_p.is_file())
        bundle = json.loads(b_p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(bundle["disposable_calib"]), 10)
        cal_qs = {r["question"].strip().lower() for r in bundle["disposable_calib"]}
        eval_qs = {r["question"].strip().lower() for r in bundle["disposable_eval"]["when2call"]}
        self.assertEqual(len(cal_qs & eval_qs), 0)
        self.assertEqual(len(bundle["disposable_eval"]["receipt"]), 2)
        self.assertEqual(len(bundle["disposable_eval"]["audiospan"]), 3)
        self.assertEqual(len(bundle["disposable_eval"]["ranking"]), 2)
        self.assertTrue((ROOT / "METHOD_AMENDMENT_V3.md").is_file())


if __name__ == "__main__":
    unittest.main()
