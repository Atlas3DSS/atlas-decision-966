"""Real PNG-only OCR and WAV-only ASR adapters for #966 AtlasDecisionCartridge.

Strict input-isolation invariant:
  - `WhisperWavOnlyAsrAdapter.transcribe_wav(audio_path)` reads ONLY the raw `.wav` file
    (never manifest transcripts or gold spans) and returns grounded word timestamps.
  - `PngOnlyReceiptOcrAdapter.extract_from_png(image_path, locale)` reads ONLY the raw `.png`
    file (never manifest reference text or ground-truth fields) and returns parsed receipt
    fields validated by exact `Fraction` + ISO-8601 verifiers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compute_hf_snapshot_provenance(model_id: str) -> Dict[str, Any]:
    """Resolve local Hugging Face snapshot directory and pin exact weight/config/tokenizer SHA-256s."""
    from huggingface_hub import snapshot_download

    snap_dir = Path(snapshot_download(model_id, local_files_only=True))
    weight_paths = sorted(
        list(snap_dir.glob("*.safetensors")) + list(snap_dir.glob("*.bin"))
    )
    weight_files: List[Dict[str, Any]] = []
    agg_h = hashlib.sha256()
    for wp in weight_paths:
        resolved = wp.resolve()
        # HF Hub stores LFS blobs directly named by their SHA-256 hex digest; verify stream hash anyway
        digest = _sha256_file_stream(resolved)
        sz = resolved.stat().st_size
        weight_files.append({"name": wp.name, "bytes": sz, "sha256": digest})
        agg_h.update(f"{wp.name}:{sz}:{digest}\n".encode("utf-8"))
    cfg_p = snap_dir / "config.json"
    tok_p = snap_dir / "tokenizer.json"
    return {
        "model_id": model_id,
        "snapshot_revision": snap_dir.name,
        "snapshot_dir": str(snap_dir),
        "weight_files": weight_files,
        "weight_sha256": agg_h.hexdigest() if weight_files else "",
        "config_sha256": _sha256_file_stream(cfg_p.resolve()) if cfg_p.is_file() else "",
        "tokenizer_sha256": _sha256_file_stream(tok_p.resolve()) if tok_p.is_file() else "",
    }


def parse_receipt_text_to_fields(ocr_text: str) -> Dict[str, Any]:
    """Deterministically parse raw OCR text from a receipt PNG into structured receipt fields.

    Leaves all arithmetic verification strictly to `verify_receipt_extraction()` (exact Fraction).
    """
    lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    date_raw: Optional[str] = None
    subtotal_raw: Optional[str] = None
    tax_raw: str = "0"
    discount_raw: str = "0"
    total_raw: Optional[str] = None
    line_items: List[Dict[str, Any]] = []

    amt_pat = r"([-+]?(?:[$€£¥]|EUR|USD)?\s*\d[\d.,\s]*(?:EUR|USD|[$€£¥])?)"

    for ln in lines:
        m_date = re.search(r"(?:date|dated)\s*[:#-]?\s*([0-9]{1,4}[-/.][0-9]{1,2}[-/.][0-9]{2,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})", ln, re.I)
        if m_date and date_raw is None:
            date_raw = m_date.group(1).strip()
            continue

        m_sub = re.search(rf"\bsub\s*total\s*[:#-]?\s*{amt_pat}", ln, re.I)
        if m_sub:
            subtotal_raw = m_sub.group(1).strip()
            continue

        m_tax = re.search(rf"\b(?:tax|vat|mwst|tva)\s*[:#-]?\s*{amt_pat}", ln, re.I)
        if m_tax:
            tax_raw = m_tax.group(1).strip()
            continue

        m_disc = re.search(rf"\b(?:discount|disc|rabatt)\s*[:#-]?\s*{amt_pat}", ln, re.I)
        if m_disc:
            val = m_disc.group(1).strip().lstrip("-").strip()
            discount_raw = val
            continue

        m_tot = re.search(rf"^\s*(?:grand\s+)?total\s*[:#-]?\s*{amt_pat}", ln, re.I)
        if m_tot:
            total_raw = m_tot.group(1).strip()
            continue

        # Line item: "<qty>x <item name> <line_total>"
        m_item = re.match(rf"^(\d+)\s*[xX]\s+(.+?)\s+{amt_pat}\s*$", ln)
        if m_item:
            line_items.append(
                {
                    "qty": int(m_item.group(1)),
                    "name": m_item.group(2).strip(),
                    "line_total": m_item.group(3).strip(),
                }
            )

    if subtotal_raw is None or total_raw is None:
        raise ValueError(f"OCR text missing required Subtotal/Total lines (subtotal={subtotal_raw!r}, total={total_raw!r})")
    return {
        "line_items": line_items,
        "subtotal": subtotal_raw,
        "tax": tax_raw,
        "discount": discount_raw,
        "total": total_raw,
        "date": date_raw,
    }


def _load_wav_mono_16k(audio_path: Path) -> Tuple[np.ndarray, int]:
    """Load PCM WAV strictly from disk and linearly resample to 16 kHz mono float32."""
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_out = int(round(len(arr) * (16000.0 / float(sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return arr, 16000


class WhisperWavOnlyAsrAdapter:
    """Real WAV-only ASR adapter using cached local `openai/whisper-small.en` (word timestamps)."""

    def __init__(self, model_id: str = "openai/whisper-small.en", *, device: str = "cpu", local_files_only: bool = True) -> None:
        import torch
        from transformers import (
            AutoModelForSpeechSeq2Seq,
            WhisperFeatureExtractor,
            WhisperTokenizerFast,
            pipeline,
        )

        self.model_id = model_id
        self.device = device
        self.provenance_info = compute_hf_snapshot_provenance(model_id)
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, local_files_only=local_files_only).to(device)
        tok = WhisperTokenizerFast.from_pretrained(model_id, local_files_only=local_files_only)
        fe = WhisperFeatureExtractor.from_pretrained(model_id, local_files_only=local_files_only)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=tok,
            feature_extractor=fe,
            device=-1 if device == "cpu" else 0,
            dtype=dtype,
        )

    def transcribe_wav(self, audio_path: str | Path) -> Dict[str, Any]:
        p = Path(audio_path)
        if not p.is_file():
            raise FileNotFoundError(f"WAV file not found: {p}")
        wav_sha = _sha256_file_stream(p)
        audio_16k, sr = _load_wav_mono_16k(p)
        out = self.pipe({"array": audio_16k, "sampling_rate": sr}, return_timestamps="word")
        word_ts: List[Dict[str, Any]] = []
        for ch in out.get("chunks") or []:
            ts = ch.get("timestamp") or (None, None)
            if ts[0] is None or ts[1] is None:
                continue
            word_ts.append(
                {
                    "word": str(ch.get("text", "")).strip(),
                    "start": round(float(ts[0]), 3),
                    "end": round(float(ts[1]), 3),
                }
            )
        return {
            "asr_model_id": self.model_id,
            "asr_weight_sha256": self.provenance_info["weight_sha256"],
            "audio_path": str(p),
            "audio_sha256": wav_sha,
            "transcript": str(out.get("text", "")).strip(),
            "word_timestamps": word_ts,
        }


class Qwen3VlPngOnlyOcrAdapter:
    """Real PNG-only OCR adapter using cached local `Qwen/Qwen3-VL-4B-Instruct` (reads ONLY the PNG image)."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-4B-Instruct", *, device: str = "cpu", local_files_only: bool = True) -> None:
        try:
            import mistral_common.protocol.instruct.request as _mreq  # type: ignore[import-untyped]
            if not hasattr(_mreq, "ReasoningEffort"):
                _mreq.ReasoningEffort = Any  # compat shim for transformers 5.13 ProcessorMixin check
        except Exception:
            pass
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model_id = model_id
        self.device = device
        self.provenance_info = compute_hf_snapshot_provenance(model_id)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if device != "cpu" else torch.float32,
            local_files_only=local_files_only,
        ).to(device)
        self.model.eval()

    def _run_png_prompt(self, image_path: str | Path, prompt_text: str, max_new_tokens: int = 256) -> Tuple[str, str]:
        import torch
        from PIL import Image

        p = Path(image_path)
        if not p.is_file():
            raise FileNotFoundError(f"PNG file not found: {p}")
        img_sha = _sha256_file_stream(p)
        img = Image.open(p).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], images=[img], return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        trimmed = gen[0][inputs["input_ids"].shape[1] :]
        return self.processor.decode(trimmed, skip_special_tokens=True).strip(), img_sha

    def ocr_png_to_text(self, image_path: str | Path) -> str:
        txt, _ = self._run_png_prompt(
            image_path,
            "Transcribe every line of this receipt image verbatim as plain text. Do not alter numbers, currency symbols, or dates.",
            max_new_tokens=256,
        )
        return txt

    def extract_fields_from_png(self, image_path: str | Path) -> Dict[str, Any]:
        ocr_text, img_sha = self._run_png_prompt(
            image_path,
            "Transcribe every line of this receipt image verbatim as plain text. Do not alter numbers, currency symbols, or dates.",
            max_new_tokens=256,
        )
        fields = parse_receipt_text_to_fields(ocr_text)
        return {
            "ocr_model_id": self.model_id,
            "ocr_weight_sha256": self.provenance_info["weight_sha256"],
            "image_sha256": img_sha,
            "raw_ocr_text": ocr_text,
            "fields": fields,
        }

    def raw_vlm_extract_without_verifier(self, image_path: str | Path, *, locale: str = "AUTO") -> Dict[str, Any]:
        """Vision-enabled Arm 1 baseline: raw VLM JSON extraction on the same PNG WITHOUT Fraction/ISO verifier."""
        prompt = (
            f"Extract the receipt fields from this image (locale hint: {locale}). "
            "Return ONLY a JSON object with keys: subtotal, tax, discount, total, iso_date (YYYY-MM-DD). "
            "Use plain decimal strings with 2 decimal places (e.g. '40.00')."
        )
        raw_txt, img_sha = self._run_png_prompt(image_path, prompt, max_new_tokens=160)
        parsed: Dict[str, Any] = {}
        m = re.search(r"\{.*\}", raw_txt, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    parsed = {str(k): str(v) for k, v in obj.items()}
            except Exception:
                pass
        return {
            "vlm_model_id": self.model_id,
            "vlm_weight_sha256": self.provenance_info["weight_sha256"],
            "image_sha256": img_sha,
            "raw_response": raw_txt,
            "parsed": parsed,
        }
