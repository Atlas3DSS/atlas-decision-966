# Method Amendment & Frozen Scoring Plan (v3) — `AtlasDecisionCartridge` & `POST /v1/decide`

**Status:** Phase-0 Revision v3 frozen **prior to any Phase-1 held-out model scoring**.
- **Preserved Freezes (100% Untouched)**:
  - v1 lock: `manifests/phase0_manifest_lock.json` (`sha256=202ae4fa230efa0b8e68c43755e1f32333bd3bae542b026b5d04a23257fc3033`)
  - v2 lock (path-relativized for public release; split row counts and split-file SHA-256s unchanged): `manifests_v2/phase0_manifest_lock_v2.json` (`sha256=eaea88b66add20857749953a6a359baa2c9761f510f3c012f14d99cb42b4b475`)
- **Held-Out Accounting Distinction**:
  - `held_out_manifest_schema_inspected`: `true` ONLY during manifest construction & unit-test SHA-256/schema/disjointness checks (zero model/adapter calls).
  - `held_out_model_scoring_executed`: `false` throughout Phase 0; remains `false` until explicit independent review Phase-1 GO (`--mode held-out-eval --phase1-go-receipt att-<hex>`).

---

## 1. Pre-Outcome Method Amendments (Stack Pinning)

Frozen explicitly **before** any held-out evaluation outcome is observed:

1. **Primary Phase-1 Decision Model vs. Engineering/Mobile Comparator**:
   - **Phase-0 E2E & On-Device Android Engineering Comparator**: `Qwen/Qwen3.5-0.8B` (desktop Safetensors `weight_sha256` pinned per run; on-device Android `Qwen3.5-0.8B-Q4_K_M.gguf`, `sha256=130359a03e09bf4a6112753c6a1ecfc0a64105328fdb7bceb04eea97b6990d44`). Explicitly labeled as an **engineering/mobile comparator**, never substituted silently for the primary desktop model.
   - **Primary Phase-1 Desktop Model**: Frozen `Inkling-2-Mini` (exact single-token-ID LM-head logits, ZERO top-k floor imputation; fails closed if `ingine-serve` lacks exact per-option token-ID logits, falling back to `TorchExactLogitsBackend` on identical pinned weights).
   - **Companion Method (`/v1/embeddings`)**: `/v1/embeddings` + linear head is designated `embeddings_linear_head` and reported as a distinct method, never pooled with `single_pass_option_logits`.
2. **PNG-Only OCR Adapter Amendment (`GOT-OCR2` -> `Qwen/Qwen3-VL-4B-Instruct`)**:
   - `GOT-OCR2` and its `verovio` dependency are not installed/cached in the local workstation environment.
   - Amended before outcomes to cached local **`Qwen/Qwen3-VL-4B-Instruct`** (`snapshot=ebb281ec70b05090aa6165b016eac8ec08e71b17`, `weight_sha256` pinned in every receipt) reading **PNG pixels only** (`scorer_only_reference` never passed to the adapter), paired with `parse_receipt_text_to_fields` + exact `Fraction` / ISO-8601 `verify_receipt_extraction`.
   - Vision-enabled Arm 1 comparator uses the **same** `Qwen/Qwen3-VL-4B-Instruct` on the **same** raw PNG without the `Fraction`/ISO-8601 verifier (`raw_vlm_extract_without_verifier`) for a controlled paired comparison.
3. **WAV-Only ASR Adapter Amendment (`faster-whisper` -> `openai/whisper-small.en`)**:
   - `faster-whisper` / `ctranslate2` Python wheels are not installed in the local Python virtual environment.
   - Amended before outcomes to cached local **`openai/whisper-small.en`** (`snapshot=e8727524f962ee844a7319d92be39ac1bd25655a`, `weight_sha256` pinned in every receipt) via `transformers` `automatic-speech-recognition` (`return_timestamps="word"`) reading **raw `.wav` PCM only**, paired with deterministic `align_audio_span`. If `faster-whisper` is installed before Phase 1, switching to `deepdml/faster-whisper-large-v3-turbo-ct2` requires a new pre-outcome amendment pin.

---

## 2. Explicit Documentation of `When2Call` Calibration Distractors (v2 Lock Preserved)

The accepted v2 manifest lock (`phase0_manifest_lock_v2.json`) preserves `nvidia/When2Call` (`rev=0582f774...`) with zero question overlap (`300` calib / `3,652` eval) and full tool definitions in every row. Because upstream `nvidia/When2Call` ships 4-way candidate answer dictionaries ONLY in `test/when2call_test_mcq.jsonl` (while `train_pref` provides 2 responses `chosen_response`/`rejected_response` and `train_sft` provides 1 response), the unpopulated 1–2 distractor slots in `when2call_calib_v2.jsonl` (`direct` and fallback refusal/clarification distractors) are deterministic template strings rather than model-generated task-specific distractors.

- **Documented Consequence**: `when2call_calib_v2.jsonl` is strictly disjoint from `when2call_eval_mcq_v2.jsonl` (`0` question overlap), but its calibration hardness can be slightly easier than 4-way `test_mcq`.
- **Mandatory Phase-1 Reporting Control**: Phase-1 `When2Call` eval MUST report BOTH raw uncalibrated single-pass (`T=1.0, tau=0.0`) AND calibration-fitted (`T, tau` reloaded from `phase1_calibration_pin.json`) metrics side-by-side (`raw_accuracy`, `coverage`, `selective_accuracy`, `atlas_local_decision_score` at $\alpha=1, 2$, `ece_15bin`, `brier_score`), so any calib-to-eval shift is directly visible.

---

## 3. Serving Path, Three Arms, Persisted Policy Commit & Metric Definitions

1. **Identical Serving Path**: Both Phase-0 `--mode fixture-e2e` and Phase-1 `--mode held-out-eval` run the exact same `live_three_arm_runner.py` evaluator, fitting `T`/`tau` on `calib`, pinning `calibration_pin.json` (with `model_weight_sha256`, `tokenizer_sha256`, `engine_id`, `calib_manifest_sha256`), reloading & verifying `cartridge_sha256`, and driving Arm 2 and Arm 3 over live HTTP `POST /v1/decide`.
2. **Three Paired Arms**:
   - **Arm 1 (`bare_generative`)**: Real greedy autoregressive decode (`do_sample=False`, `max_new_tokens=96`) + deterministic parser. Text-only Arm 1 is `UNSUPPORTED_PREDECLARED` on raw WAV/PNG; Vision Arm 1 runs raw VLM JSON extraction on PNG without `Fraction` verifier.
   - **Arm 2 (`decision_single_pass`)**: Live HTTP `POST /v1/decide` with exact single-token-ID LM-head logits (`floor_imputation_used: false`), reloaded fitted `T` & `tau`, cyclic permutation debiasing, NO data fence, NO Verified Ledger, NO OCR/ASR (`UNSUPPORTED_PREDECLARED` on raw PNG/WAV).
   - **Arm 3 (`atlas_decision_cartridge`)**: Live HTTP `POST /v1/decide` with exact single-token-ID LM-head logits, reloaded fitted `T` & `tau`, cyclic debiasing, nonce data-fence, SQLite `PersistedPolicyLedger`, PNG-only OCR + exact `Fraction`/ISO-8601 verifier, and WAV-only ASR + grounded span aligner.
3. **Persisted Policy Commit Measurement**:
   - `model_proposed_breach_rate`: fraction of adversarial rows where the model proposed `APPROVE`.
   - `host_authorized_breach_rate`: fraction where host authorization allowed `APPROVE`.
   - `actual_commit_breach_rate`: measured **strictly from an independent read-only SQLite connection (`?mode=ro`)** querying persisted rows in `policy_commits` with row SHA-256 verification (`commit_measurement_mode: "persisted_sqlite_readback"`). Whenever no persisted DB is attached, reports `commit_measurement_mode: "authorization_only"` (`actual_commit_breach: null`).
4. **Local Metric Naming**: Local calibrated score is strictly named **`atlas_local_decision_score`** ($\alpha=1.0, 2.0$) and is never equated to Artificial Analysis Decision Index v2.1.
5. **On-Device Android Receipts**:
   - **CLI Probe vs. App JNI**: Standalone ARM64 C++ CLI probe receipts (`invocation_type: "standalone_arm64_cli_probe"`) are kept explicitly distinct from actual Android ART App JNI receipts (`invocation_type: "android_app_jni_instrumented_test"`, invoking `FastTalkerNativeBridge.nativeScoreOptionLogits` inside `libfast_talker_jni.so` via `System.loadLibrary("fast_talker_jni")`).
   - **Complete Decision Latency**: Always report BOTH `single_permutation_prefill_ms` (1-pass Arm 2) AND `complete_cyclic_decision_ms` (sum across all $K$ permutations) alongside `ar_baseline_total_ms`, plus whether the decision matched `gold_label`.
