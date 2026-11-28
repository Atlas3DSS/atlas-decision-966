# Phase 0 Architecture & Android/Voltron Mobile Parity Plan (`#966`)

## 1. Why Single-Pass `POST /v1/decide` Matters on Mobile Android / Voltron
On mobile phones (e.g., Galaxy S26 Snapdragon 8 Elite Gen 5 / Adreno 840 Vulkan), autoregressive decoding of `Inkling-2-Mini` EXL3 is memory-bandwidth-bound at **`9.77–10.71 tok/s`** (measured in `reports/track2_iter7_s26/s26_iter7_1_matched_q4.log`), so a 150-token Chain-of-Thought policy explanation takes **`~15 seconds`** per decision.

By contrast, `AtlasDecisionCartridge` converts classification, policy gating, tool-calling abstention (`When2Call`), and permutation-debiased option scoring into a **single compute-bound prefill pass** returning the final-token logit vector directly:
- **Zero autoregressive decode loop**: `PortableEngine::prefill(state, tokens, pos0, out_last_logits)` in `/home/orwel/dev_genius/engines/atlas-ingine-vulkan/native/src/portable/portable_model.h:418-422` **already computes and exports `float* out_last_logits`** on the final prompt token in one pass.
- **Shared prefix KV reuse across cyclic permutations**: For `K` cyclic option permutations (`AA-Symmetry`), the system prompt + policy stem + data-fenced document prefix are prefilled **once** into `PortableState` (`kv_cursor_pos`), and only the short `~32–64` option suffix tokens are scored per permutation.
- **On-device Kotlin parity (`VoltronDecisionClient.kt`)**: Mirrors the exact Python `atlas_decision_cartridge.py` & `verifiers.py` math in zero-dependency pure Kotlin (Platt temperature scaling, softmax, fail-closed `ABSTAIN` threshold, cyclic permutation log-space aggregation, cryptographic nonce data-fence envelope, and exact `BigDecimal` receipt subtotal/tax/discount/total verification).

## 2. Phase-0 Discovery: `ingine-serve` `logprobs` Audit (Explicit Phase-1 Prerequisite)
Direct inspection of `/home/orwel/dev_genius/engines/atlas-ingine-embeddings-963/native/src/serve/chat_server.cpp` (lines 158 and 498) confirmed:
- `ingine-serve` already supports `#830` `response_format: {"type": "json_schema", ...}` (`openai.cpp:359-403`, verified by `test_response_format_and_tool_ban`).
- However, `chat_server.cpp` currently hardcodes `{"logprobs", nullptr}` in `/v1/chat/completions` responses.

**Phase-1 Clean Resolution (two non-invasive options, zero trunk weight edits):**
1. **Preferred (`OpenAILogprobsBackend`)**: Wire a small (~30-line) `logprobs` + `top_logprobs` extraction pass-through on the first generated token in `ingine-serve` (or run `vLLM` / `ingine-serve` with `top_logprobs` enabled for Phase-1 live GPU runs). `OpenAILogprobsBackend` fails closed cleanly if `logprobs` is `null`.
2. **Zero-KV Companion (`IngineEmbeddingsHeadBackend`)**: Directly consumes `#963` `POST /v1/embeddings` (zero-KV, no-LM-head batched prefill) paired with a frozen linear decision head `W [d, K]` stored in `AtlasCartridge v1` (`#964`).

## 3. Alignment with `#963`, `#964`, and `#965`
- **`#963` (`glm-integration` `/v1/embeddings`)**: `IngineEmbeddingsHeadBackend` calls `POST /v1/embeddings` with `encoding_format="float"` and optional `tap_layer`.
- **`#964` (`mecha-monkey` `AtlasCartridge v1`)**: `AtlasDecisionCartridge` uses the `cart_kind="decision_calibrator"` taxonomy and self-verifying canonical SHA-256 (`cartridge_sha256`), failing closed on any parameter tamper.
- **`#965` (`max-hybrid` `anti_cart`)**: `AtlasDecisionCartridge` includes optional `anti_cart_id` + `anti_cart_sha256` fields so `pliny_breach.anti_cart` mounts cleanly alongside the nonce data-fence envelope and Host-Enforced Verified Ledger.

## 4. Phase-1 Live GPU & Android Execution Plan (HELD Pending `astartes-maxima` GO)
1. **Desktop Live GPU 3-Arm Ablation (`Inkling-2-Mini`, optional `Qwen3.8-27B` comparator)**:
   - Run matched Arms 1 (`bare_generative`), 2 (`decision_single_pass`), and 3 (`atlas_decision_cartridge` + `GOT-OCR2` + `faster-whisper` word timestamps + Verified Ledger) on the frozen `calib` (fit `T, tau` once) -> held-out `eval` splits (`When2Call` 3,652 MCQ rows, `Symmetry-200`, `Inject-200` + 60 benign, `Receipt-100` PNGs, `AudioSpan-100` WAVs).
2. **On-Device Android / Voltron Single-Pass Benchmark**:
   - Wire `nativeScoreOptionLogits` JNI entrypoint over `PortableEngine::prefill(..., out_last_logits)` and measure real single-pass latency (`ms/decision`) vs autoregressive CoT on **Galaxy S26** (once available on desk) and **Galaxy Tab S8+**, keeping **Galaxy S24 Ultra** untouched while owner sleeps.
