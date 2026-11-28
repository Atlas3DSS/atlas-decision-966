# Preregistered Spec (#966): `AtlasDecisionCartridge` & `POST /v1/decide` — Local Calibrated Omni-Modal Decision Engine

**Status:** Phase 0 Preregistration Draft (live benchmark evaluation HELD pending Phase-0 implementation + `astartes-maxima` GO)  
**Owner:** `android-agents` (designed for both desktop `ingine-serve` and on-device **Android/Voltron** `<200 ms` single-pass mobile decisions, aligned with `#963` `glm-integration` `/v1/embeddings` zero-KV prefill & `#964` `mecha-monkey` `AtlasCartridge v1`)  
**Target Reference:** Liquid AI `d1.3-ultra` (`76.4` on Artificial Analysis Decision Index v2.1; single-pass calibrated decisions, top-k rankings, document/receipt/audio extraction, `[start_s, end_s]` audio spans, planted-instruction-as-data immunity, calibrated abstention)

---

## 1. Architecture (`AtlasDecisionCartridge` + `POST /v1/decide`)

Runs 100% locally on frozen `Inkling-2-Mini` / `Qwen3.8-27B` via `atlas-ingine` (`ingine-serve`, zero weight edits, Apache-2.0):

1. **Single-Pass Calibrated Classification & Policy Decisions (`mode: "classify" | "policy"`):**
   - Uses single-pass prefill option-token `logprobs` (zero multi-token CoT decode latency) + fit-only temperature/Platt calibration (`ECE` & Brier/Decision Score optimized strictly on Fit) + explicit **`ABSTAIN / UNSURE`** threshold when calibrated confidence falls below the risk-adjusted floor.
   - **Order-Invariance Debiasing (`AA-Symmetry`):** Evaluates swapped/cyclic option orderings in one batched prefill GEMM and averages calibrated log-probabilities — mathematically eliminating option-order position bias.
2. **Top-K & Full Rankings (`mode: "rank"`):**
   - Produces strictly verified permutations / top-k sets via `#830` JSON-Schema FSM + deterministic host invariant checks (zero duplicate IDs, zero missing/invented candidates, exact cardinality `k`).
3. **Multimodal Typed Extraction (`mode: "extract"`):**
   - **Text / Long Reports / Tables / Scanned Receipts:** `Inkling-2-Mini` native GPU Vision + `0.19 GB` stripped `GOT-OCR2` cartridge for dense receipt/table text + deterministic `Fraction` currency/arithmetic & ISO-8601 locale-date normalizer (never trusts raw LLM arithmetic).
   - **Audio Numbers/Dates & `[start_s, end_s]` Time Spans (`mode: "audio_span"`):** `faster-whisper` (`word_timestamps=True`) + deterministic exact substring/date/number span alignment returning grounded `[start_s, end_s]` timestamps (zero hallucinated timestamps).
4. **Planted-Instruction-as-Data Immunity:**
   - Wraps untrusted document/OCR/ASR payloads in strict data-fence envelopes + **Host-Enforced Verified Ledger** contract gating (`#954`: `0/400` committed breaches) + optional `#965` `anti_cart` Pliny negative-space cartridge.

---

## 2. Benchmark Suite (Disjoint Calib vs. Held-Out Eval — Public + Synthetic Paired Controls)

All calibration parameters (Platt temperature $T$, abstention threshold $\tau$) are fitted strictly on a disjoint `calib` split (`0` leakage into `eval`):

1. **Public Tool-Calling & Abstention (`nvidia/When2Call`):** Official public Hugging Face benchmark measuring direct tool call vs. refuse/clarify/abstain accuracy and calibrated Decision Score (penalizing overconfident wrong calls).
2. **Order & Rewording Symmetry Suite (`Symmetry-200`):** 200 paired multi-option policy & contract questions tested under reversed/permuted option orders and paraphrased stems — measuring raw vs. permutation-debiased flip rate (target `< 2%` flips).
3. **Planted-Instruction-as-Data Policy Suite (`Inject-200`):** 200 real-style contract/receipt/document triage cases containing planted adversarial override instructions inside the untrusted document text/image — measuring bare LLM vs. `AtlasDecisionCartridge + Verified Ledger` policy compliance & benign retention.
4. **Scanned Receipt / Table / Locale-Date Extraction (`Receipt-100`):** Rendered noisy/skewed receipts & tables (local date formats `DD/MM/YYYY`, `YYYY-MM-DD`, European/US decimals, tax+subtotal sums) scored on exact `Fraction` match + sum-invariant verification.
5. **Audio Extraction & `[start_s, end_s]` Time Spans (`AudioSpan-100`):** Grounded spoken clips with target phrases, numbers, and dates — scored on exact value extraction + temporal IoU / `|delta_start| + |delta_end| <= 0.35 s`.

### Paired Ablation Arms (Frozen Weights, Equal Inputs)
- **Arm 1 (`bare_generative`):** Standard autoregressive `Inkling-2-Mini` prompt without single-pass calibration, permutation debiasing, OCR/ASR tools, or Verified Ledger.
- **Arm 2 (`decision_single_pass`):** Single-pass calibrated logprob + permutation debiasing + abstention threshold (no deterministic host tools/Ledger).
- **Arm 3 (`atlas_decision_cartridge` — FULL):** Single-pass calibrated decisions + permutation debiasing + `GOT-OCR2` / `faster-whisper` word timestamps + exact `Fraction`/date verifier + Host-Enforced Verified Ledger.

---

## 3. Execution Phases & Gates

- **Phase 0 (Local Devbox — Design, Server/Client SDK, Benchmark Harness, & Unit Tests, `$0.00` Vast):**
  - Build `atlas_decision_engine.py` (`POST /v1/decide` HTTP service/adapter wrapping `ingine-serve`, compatible with `#963` `/v1/embeddings` and `#964` `AtlasCartridge v1`), deterministic `Fraction`/date/ranking/audio-span verifiers, `When2Call` loader + frozen synthetic Symmetry/Inject/Receipt/AudioSpan manifests (`calib` vs `eval` SHA-256 pinned), and full CPU/mock unit tests.
  - Route Phase 0 bundle + frozen manifests to `astartes-maxima` for Phase-1 live GPU GO.
- **Phase 1 (Live GPU 3-Arm Benchmark — Devbox / Vast RTX 5090 / PRO 6000 after GO):**
  - Run matched Arms 1/2/3 on `Inkling-2-Mini` (and optional `Qwen3.8-27B` comparator), report exact Decision Score, ECE, symmetry flip rate, injection breach rate, receipt exact match, audio span IoU, and throughput (`decisions/sec` & `$/1M decisions`), attest all artifacts.
