# AtlasDecisionCartridge (`POST /v1/decide`)

Local single-pass calibrated omni-modal decision engine designed for desktop (`ingine-serve` / PyTorch exact LM-head logits) and on-device Android/Voltron mobile runtimes (`libfast_talker_jni.so`), with zero base-weight edits.

## Architecture & Capabilities
- **Exact Single-Token-ID Logits (Zero Floor Imputation):** Evaluates option probabilities directly from the LM head (`single_pass_option_logits`, fail-closed on multi-token labels) with cyclic option-order permutation debiasing and calib-fitted Platt temperature $T$ + abstention threshold $\tau$.
- **Top-K & Full Ranking (`mode: "rank"`):** Permutation-debiased candidate scoring with JSON-Schema FSM and deterministic host permutation/cardinality verification.
- **Multimodal Extraction (`mode: "extract"` & `mode: "audio_span"`):** PNG-only OCR (`Qwen/Qwen3-VL-4B-Instruct`) paired with exact `fractions.Fraction` currency/sum-invariant and ISO-8601 locale-date verifiers; WAV-only ASR (`openai/whisper-small.en`) paired with deterministic grounded `[start_s, end_s]` word-timestamp span alignment.
- **Data-Fence & Persisted Policy Ledger:** Cryptographic nonce-bound `<ATLAS_UNTRUSTED_DATA>` envelopes plus an append-only SQLite `PersistedPolicyLedger` with independent read-only (`?mode=ro`) commit readback verification.

## Key Files
- [PREREGISTERED_DECISION_CARTRIDGE_SPEC.md](PREREGISTERED_DECISION_CARTRIDGE_SPEC.md) — Preregistered architecture and benchmark specification
- [METHOD_AMENDMENT_V3.md](METHOD_AMENDMENT_V3.md) — Pre-outcome stack amendments, When2Call calibration distractor documentation, and frozen v3 scoring plan
- [PHASE0_ANDROID_MOBILE_PARITY_PLAN.md](PHASE0_ANDROID_MOBILE_PARITY_PLAN.md) — Android JNI & Kotlin client parity plan
- [src/live_three_arm_runner.py](src/live_three_arm_runner.py) — Three-arm evaluator driving live HTTP `POST /v1/decide` servers (`--mode fixture-e2e` and `--mode held-out-eval`)
- [src/atlas_decision_engine.py](src/atlas_decision_engine.py) — `POST /v1/decide` HTTP service and backend adapters
- [src/atlas_decision_cartridge.py](src/atlas_decision_cartridge.py) — SHA-256 verifiable cartridge schema, Platt calibration, cyclic debiasing, and `atlas_local_decision_score`
- [src/verifiers.py](src/verifiers.py) — Data fence, SQLite `PersistedPolicyLedger`, ranking verifier, exact `Fraction`/ISO-8601 receipt verifier, and audio span aligner
- [src/multimodal_adapters.py](src/multimodal_adapters.py) — Strict PNG-only OCR and WAV-only ASR adapters with HF snapshot weight SHA-256 pinning
- [manifests_v2/phase0_manifest_lock_v2.json](manifests_v2/phase0_manifest_lock_v2.json) & [manifests_v2/disposable_suite_bundle_v3.json](manifests_v2/disposable_suite_bundle_v3.json) — Hash-pinned manifest locks and disposable fixture bundle
- [phase0_v3_out/desktop_fixture_e2e_report.json](phase0_v3_out/desktop_fixture_e2e_report.json) & [phase0_v3_out/tabs8p_app_jni_receipt.json](phase0_v3_out/tabs8p_app_jni_receipt.json) — Phase-0 v3 desktop GPU `/v1/decide` and Galaxy Tab S8+ App JNI disposable-fixture receipts

## Reproduction (CPU Unit Tests)
```sh
python3 -B -m unittest discover -s src -p 'test_atlas_decision_966*.py' -v
```

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
