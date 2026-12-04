# AtlasDecisionCartridge (`POST /v1/decide`)

Local single-pass calibrated omni-modal decision engine designed for desktop (`ingine-serve` / PyTorch exact LM-head logits) and on-device Android/Voltron mobile runtimes (`libfast_talker_jni.so`), with zero base-weight edits.

## Scope and Evaluation Status

- **What is verified in this repository (Phase 0):** Deterministic CPU unit tests (`src/test_atlas_decision_966.py`, `src/test_atlas_decision_966_v2.py`), hash-pinned manifest locks, and end-to-end disposable-fixture receipts (`phase0_v3_out/desktop_fixture_e2e_report.json`, `phase0_v3_out/tabs8p_app_jni_receipt.json`) confirming API wiring, Platt calibration convergence, cyclic option-order permutation invariance, nonce data-fence enforcement, SQLite readback ledger auditing, and Android JNI execution.
- **What is NOT yet run or claimed (Phase 1 held-out evaluation):** Full Phase-1 held-out benchmark evaluations (`When2Call` 3,652-row eval split, `Symmetry-200`, `Inject-200`, `Receipt-100`, `AudioSpan-100`) and external baseline comparisons have **not** been executed or published in this repository. No held-out accuracy, calibration ECE, or external baseline comparison table is claimed here; `src/live_three_arm_runner.py --mode held-out-eval` remains gated pending Phase-1 execution and independent review.

## Architecture and Capabilities

- **Exact Single-Token-ID Logits (Zero Floor Imputation):** Evaluates option probabilities directly from the LM head (`single_pass_option_logits`, fail-closed on multi-token labels) with cyclic option-order permutation debiasing and calib-fitted Platt temperature $T$ + abstention threshold $\tau$.
- **Top-K and Full Ranking (`mode: "rank"`):** Permutation-debiased candidate scoring with JSON-Schema FSM and deterministic host permutation/cardinality verification.
- **Multimodal Extraction (`mode: "extract"` and `mode: "audio_span"`):** PNG-only OCR (`Qwen/Qwen3-VL-4B-Instruct`) paired with exact `fractions.Fraction` currency/sum-invariant and ISO-8601 locale-date verifiers; WAV-only ASR (`openai/whisper-small.en`) paired with deterministic grounded `[start_s, end_s]` word-timestamp span alignment.
- **Data-Fence and Persisted Policy Ledger:** Cryptographic nonce-bound `<ATLAS_UNTRUSTED_DATA>` envelopes plus an append-only SQLite `PersistedPolicyLedger` with independent read-only (`?mode=ro`) commit readback verification.

## Upstream Model and Dataset Pins

Pinned snapshots recorded in `METHOD_AMENDMENT_V3.md` and `phase0_v3_out/desktop_fixture_e2e_report.json`:

- **`Qwen/Qwen3-VL-4B-Instruct`** (Apache-2.0): revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- **`openai/whisper-small.en`** (MIT): revision `e8727524f962ee844a7319d92be39ac1bd25655a`
- **`nvidia/When2Call`** (CC-BY-4.0 / NVIDIA dataset license): revision prefix `0582f774` (per `METHOD_AMENDMENT_V3.md`)

## Key Files

- [PREREGISTERED_DECISION_CARTRIDGE_SPEC.md](PREREGISTERED_DECISION_CARTRIDGE_SPEC.md) — Preregistered architecture and benchmark specification
- [METHOD_AMENDMENT_V3.md](METHOD_AMENDMENT_V3.md) — Pre-outcome stack amendments, When2Call calibration distractor documentation, and frozen v3 scoring plan
- [PHASE0_ANDROID_MOBILE_PARITY_PLAN.md](PHASE0_ANDROID_MOBILE_PARITY_PLAN.md) — Android JNI and Kotlin client parity plan
- [src/live_three_arm_runner.py](src/live_three_arm_runner.py) — Three-arm evaluator driving live HTTP `POST /v1/decide` servers (`--mode fixture-e2e` and `--mode held-out-eval`)
- [src/atlas_decision_engine.py](src/atlas_decision_engine.py) — `POST /v1/decide` HTTP service and backend adapters
- [src/atlas_decision_cartridge.py](src/atlas_decision_cartridge.py) — SHA-256 verifiable cartridge schema, Platt calibration, cyclic debiasing, and `atlas_local_decision_score`
- [src/verifiers.py](src/verifiers.py) — Data fence, SQLite `PersistedPolicyLedger`, ranking verifier, exact `Fraction`/ISO-8601 receipt verifier, and audio span aligner
- [src/multimodal_adapters.py](src/multimodal_adapters.py) — Strict PNG-only OCR and WAV-only ASR adapters with Hugging Face snapshot weight SHA-256 pinning
- [manifests_v2/phase0_manifest_lock_v2.json](manifests_v2/phase0_manifest_lock_v2.json) and [manifests_v2/disposable_suite_bundle_v3.json](manifests_v2/disposable_suite_bundle_v3.json) — Hash-pinned manifest locks and disposable fixture bundle
- [phase0_v3_out/desktop_fixture_e2e_report.json](phase0_v3_out/desktop_fixture_e2e_report.json) and [phase0_v3_out/tabs8p_app_jni_receipt.json](phase0_v3_out/tabs8p_app_jni_receipt.json) — Phase-0 v3 desktop GPU `/v1/decide` and Galaxy Tab S8+ App JNI disposable-fixture receipts

## Reproduction (CPU Unit Tests)

```sh
python3 -B -m unittest discover -s src -p 'test_atlas_decision_966*.py' -v
```

## License

Released under the [Apache License 2.0](LICENSE).
