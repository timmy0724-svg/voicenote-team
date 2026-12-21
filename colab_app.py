"""
聲影筆記 VoiceNote Studio — Google Colab 免費 GPU 版（$0 API 費用）
使用 faster-whisper（語音轉錄，強化中英夾雜與 hotwords）+ librosa/scikit-learn（免 Token 聲紋分群）
+ Ollama Qwen2.5（中英夾雜校對、中文翻譯與會議重點整理）
"""

import ctypes
import gc
import glob
import inspect
import json
import os
import re
import site
import subprocess
import tempfile
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import requests
from opencc import OpenCC

# -------------------- Configuration --------------------

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = os.environ.get("VOICENOTE_OLLAMA_MODEL", "qwen2.5:7b")
GLOSSARY_URL = os.environ.get(
    "VOICENOTE_GLOSSARY_URL",
    "https://raw.githubusercontent.com/timmy0724-svg/voicenote-team/main/glossary.txt",
)
GLOSSARY_EDIT_URL = os.environ.get(
    "VOICENOTE_GLOSSARY_EDIT_URL",
    "https://github.com/timmy0724-svg/voicenote-team/edit/main/glossary.txt",
)
OUTPUT_DIR = Path(tempfile.gettempdir()) / "voicenote_exports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cc_s2twp = OpenCC("s2twp")
cc_tw2s = OpenCC("tw2s")

_whisper_cache = {"name": None, "model": None, "device": None}
_cuda_libs_preloaded = False
_glossary_cache = None


# -------------------- Team Glossary Auto-Sync --------------------

def parse_glossary_text(raw: str) -> dict:
    """
    Parse team glossary.txt supporting 3 simple formats:
      1. Plain term(s):       Via
      2. Mishearing fix:      密亞 | 維亞 => Via
      3. Translation note:    SI = SI（系統整合商）
    """
    terms = []
    replacements = []
    notes = []

    for raw_line in (raw or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" in line:
            left, right = line.split("=>", 1)
            target = right.strip()
            if not target:
                continue
            terms.append(target)
            for alias in left.split("|"):
                src = alias.strip()
                if src and src.lower() != target.lower():
                    replacements.append((src, target))
        elif "=" in line:
            left, right = line.split("=", 1)
            term = left.strip()
            note = right.strip()
            if term:
                terms.append(term)
                if note:
                    notes.append(f"{term} = {note}")
        else:
            for item in re.split(r"[,，、;；]+", line):
                cleaned = item.strip()
                if cleaned:
                    terms.append(cleaned)

    # Deduplicate preserving order
    seen_terms = set()
    uniq_terms = []
    for t in terms:
        k = t.lower()
        if k not in seen_terms:
            seen_terms.add(k)
            uniq_terms.append(t)

    seen_rep = set()
    uniq_replacements = []
    for src, dst in replacements:
        k = src.lower()
        if k not in seen_rep:
            seen_rep.add(k)
            uniq_replacements.append((src, dst))
    # Longer source phrases first so multi-char fixes match before substrings
    uniq_replacements.sort(key=lambda pair: len(pair[0]), reverse=True)

    seen_notes = set()
    uniq_notes = []
    for n in notes:
        k = n.lower()
        if k not in seen_notes:
            seen_notes.add(k)
            uniq_notes.append(n)

    return {
        "terms": uniq_terms,
        "replacements": uniq_replacements,
        "notes": uniq_notes,
    }


def apply_glossary_replacements(text: str, replacements: list[tuple[str, str]]) -> str:
    """Apply deterministic 0ms mishearing fixes with ASCII-boundary safety for mixed CJK/English text."""
    if not text or not replacements:
        return text
    out = text
    for src, dst in replacements:
        if not src:
            continue
        prefix = r"(?<![A-Za-z0-9_])" if re.match(r"^[A-Za-z0-9_]", src) else ""
        suffix = r"(?![A-Za-z0-9_])" if re.search(r"[A-Za-z0-9_]$", src) else ""
        pattern = prefix + re.escape(src) + suffix
        out = re.sub(pattern, lambda _m, d=dst: d, out, flags=re.IGNORECASE)
    return out


def load_team_glossary(force_refresh: bool = False) -> dict:
    """Fetch team glossary.txt from GitHub (with cache-buster) and fallback to local file."""
    global _glossary_cache
    if _glossary_cache is not None and not force_refresh:
        return _glossary_cache

    raw_text = ""
    loaded_from = "尚未載入（離線或無詞彙）"

    if GLOSSARY_URL:
        try:
            sep = "&" if "?" in GLOSSARY_URL else "?"
            url = f"{GLOSSARY_URL}{sep}t={int(time.time())}"
            resp = requests.get(url, timeout=6, headers={"Cache-Control": "no-cache"})
            if resp.ok and resp.text.strip():
                raw_text = resp.text
                loaded_from = "GitHub 團隊詞庫"
        except Exception:
            pass

    if not raw_text:
        candidates = [Path("glossary.txt")]
        file_ref = globals().get("__file__")
        if file_ref:
            candidates.append(Path(file_ref).resolve().parent / "glossary.txt")
        for p in candidates:
            if p.exists():
                try:
                    raw_text = p.read_text(encoding="utf-8")
                    loaded_from = f"本地檔案 ({p.name})"
                    break
                except Exception:
                    pass

    parsed = parse_glossary_text(raw_text)
    loaded_at = time.strftime("%H:%M:%S")
    n_t = len(parsed["terms"])
    n_r = len(parsed["replacements"])
    n_n = len(parsed["notes"])
    if n_t or n_r or n_n:
        summary = f"✅ 已同步（{n_t} 個詞彙 · {n_r} 條誤聽糾正 · {n_n} 條翻譯對照｜{loaded_from} {loaded_at}）"
    else:
        summary = f"ℹ️ 目前未載入團隊詞彙（{loaded_from}）"

    parsed.update({
        "loaded_from": loaded_from,
        "loaded_at": loaded_at,
        "summary_text": summary,
        "edit_url": GLOSSARY_EDIT_URL,
    })
    _glossary_cache = parsed
    return parsed


def preload_nvidia_cuda_libs():
    """Preload cuDNN / cuBLAS .so libraries from PyTorch, nvidia pip wheels, and system CUDA dirs so CTranslate2 uses T4 GPU reliably."""
    global _cuda_libs_preloaded
    if _cuda_libs_preloaded:
        return
    _cuda_libs_preloaded = True
    try:
        search_roots = list(site.getsitepackages())
        try:
            user_site = site.getusersitepackages()
            if user_site:
                search_roots.append(user_site)
        except Exception:
            pass

        lib_dirs = []
        try:
            import torch
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if os.path.isdir(torch_lib):
                lib_dirs.append(torch_lib)
        except Exception:
            pass

        for root in search_roots:
            for sub in ("nvidia/cudnn/lib", "nvidia/cublas/lib", "nvidia/cuda_runtime/lib", "torch/lib"):
                d = os.path.join(root, sub)
                if os.path.isdir(d):
                    lib_dirs.append(d)

        for sys_dir in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib", "/usr/local/lib", "/usr/lib/x86_64-linux-gnu"):
            if os.path.isdir(sys_dir):
                lib_dirs.append(sys_dir)

        # Deduplicate preserving priority order
        lib_dirs = list(dict.fromkeys(lib_dirs))
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur_ld] if cur_ld else []))
            loaded = []
            # Load base cuDNN/cuBLAS libs before dependent ops/cnn libs
            patterns = (
                "libcudnn.so.9*",
                "libcudnn_ops.so.9*",
                "libcudnn_cnn.so.9*",
                "libcudnn.so*",
                "libcudnn_ops.so*",
                "libcudnn_cnn.so*",
                "libcublasLt.so*",
                "libcublas.so*",
            )
            seen_so = set()
            for d in lib_dirs:
                for pattern in patterns:
                    for so_path in sorted(glob.glob(os.path.join(d, pattern))):
                        real = os.path.realpath(so_path)
                        if real in seen_so:
                            continue
                        seen_so.add(real)
                        try:
                            ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                            loaded.append(os.path.basename(so_path))
                        except OSError:
                            pass
            if loaded:
                print(f"⚡ 已預載 CUDA/cuDNN 函式庫：{', '.join(dict.fromkeys(loaded[:8]))}", flush=True)
    except Exception:
        pass


# -------------------- Time & Formatting Helpers --------------------

def format_hms(seconds: float) -> str:
    sec = max(0, int(seconds or 0))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round((seconds or 0.0) * 1000)))
    ms = ms_total % 1000
    sec_total = ms_total // 1000
    s = sec_total % 60
    min_total = sec_total // 60
    m = min_total % 60
    h = min_total // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (name or "voicenote").strip())
    return cleaned[:50] or "voicenote"


def convert_chinese_script(text: str, target_zh: str) -> str:
    if not text:
        return ""
    return cc_tw2s.convert(text) if target_zh == "zh-CN" else cc_s2twp.convert(text)


def resolve_uploaded_path(media_file) -> str:
    if isinstance(media_file, str):
        return media_file
    if isinstance(media_file, dict):
        return media_file.get("path") or media_file.get("name") or ""
    return getattr(media_file, "name", "") or str(media_file)


def extract_hotwords(context_prompt: str, file_name: str = "", extra_terms: list[str] | None = None) -> str:
    """Extract clean English/proper-noun terms for faster-whisper hotwords boosting."""
    tokens = []
    if context_prompt:
        for item in re.split(r"[,，、;；\n]+", context_prompt):
            cleaned = item.strip()
            if cleaned and len(cleaned) <= 40:
                tokens.append(cleaned)
    if extra_terms:
        for item in extra_terms:
            cleaned = (item or "").strip()
            if cleaned and len(cleaned) <= 40:
                tokens.append(cleaned)
    if file_name:
        stem = Path(file_name).stem
        for word in re.findall(r"[A-Za-z][A-Za-z0-9._+-]{1,}", stem):
            if word.lower() not in ("and", "the", "for", "with", "mp4", "mp3", "wav", "m4a", "mov", "rec", "recording"):
                tokens.append(word)
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for t in tokens:
        key = t.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return " ".join(uniq[:40])


def has_substantial_english(text: str) -> bool:
    """Detect whether a segment contains enough English words to warrant Chinese translation."""
    words = re.findall(r"[A-Za-z]{2,}", text or "")
    return len(words) >= 4


# -------------------- Audio Extraction & Acoustic Diarization --------------------

def extract_wav_16k(media_path: str) -> str:
    """Use ffmpeg to extract 16kHz mono PCM WAV from any audio or video file."""
    out_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    cmd = [
        "ffmpeg", "-y", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        out_wav,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 100:
        raise RuntimeError(f"ffmpeg 無法解析此影音檔案，請確認檔案包含音軌且未損毀。\n{proc.stderr[-300:]}")
    return out_wav


def load_wav_16k_float32(wav_path: str) -> np.ndarray:
    """Read 16kHz mono 16-bit PCM WAV into float32 ndarray, bypassing PyAV completely."""
    with wave.open(wav_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def diarize_segments_acoustic(wav_path: str, segments: list[dict], speaker_setting: str) -> list[dict]:
    """
    Zero-token, offline acoustic speaker clustering using MFCC + spectral features.
    Safe against short segments and requires no HuggingFace token.
    """
    if not segments:
        return segments
    if speaker_setting == "1":
        for seg in segments:
            seg["speaker"] = "講者 A"
        return segments

    try:
        import librosa
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        y = load_wav_16k_float32(wav_path)
        sr = 16000
        features = []
        valid_indices = []

        for idx, seg in enumerate(segments):
            try:
                s_sample = max(0, int(seg["start_sec"] * sr))
                e_sample = min(len(y), int(seg["end_sec"] * sr))
                clip = y[s_sample:e_sample]
                if len(clip) < int(0.45 * sr):
                    continue
                n_fft = min(2048, len(clip))
                mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=20, n_fft=n_fft)
                if mfcc.shape[1] >= 9:
                    delta_mean = np.mean(librosa.feature.delta(mfcc), axis=1)
                else:
                    delta_mean = np.zeros(mfcc.shape[0], dtype=float)
                zcr = librosa.feature.zero_crossing_rate(y=clip)
                centroid = librosa.feature.spectral_centroid(y=clip, sr=sr, n_fft=n_fft)
                vec = np.concatenate([
                    np.mean(mfcc, axis=1),
                    np.std(mfcc, axis=1),
                    delta_mean,
                    [float(np.mean(zcr)), float(np.mean(centroid))],
                ])
                if np.all(np.isfinite(vec)):
                    features.append(vec)
                    valid_indices.append(idx)
            except Exception:
                continue

        if len(features) < 2:
            for seg in segments:
                seg["speaker"] = "講者 A"
            return segments

        X = StandardScaler().fit_transform(np.vstack(features))

        if speaker_setting == "auto":
            max_k = min(5, len(features) - 1)
            best_k = 1
            best_score = 0.16
            best_labels = np.zeros(len(features), dtype=int)
            for k in range(2, max_k + 1):
                model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
                labels = model.fit_predict(X)
                if len(set(labels)) < 2:
                    continue
                score = silhouette_score(X, labels, metric="cosine")
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = labels
            cluster_labels = best_labels if best_k >= 2 else np.zeros(len(features), dtype=int)
        else:
            target_k = min(int(speaker_setting), len(features))
            if target_k <= 1:
                cluster_labels = np.zeros(len(features), dtype=int)
            else:
                model = AgglomerativeClustering(n_clusters=target_k, metric="cosine", linkage="average")
                cluster_labels = model.fit_predict(X)

        remap = {}
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        assigned = {}
        for seg_idx, raw_lbl in zip(valid_indices, cluster_labels):
            if raw_lbl not in remap:
                remap[raw_lbl] = f"講者 {letters[len(remap) % len(letters)]}"
            assigned[seg_idx] = remap[raw_lbl]

        last_speaker = "講者 A"
        for idx, seg in enumerate(segments):
            if idx in assigned:
                last_speaker = assigned[idx]
            seg["speaker"] = last_speaker
        return segments
    except Exception:
        for seg in segments:
            seg["speaker"] = "講者 A"
        return segments


# -------------------- Whisper Transcription --------------------

MODEL_ALIAS_MAP = {
    "large-v3（中英夾雜最準・推薦）": "large-v3",
    "turbo（速度最快）": "turbo",
    "medium": "medium",
    "small": "small",
    "large-v3-turbo": "turbo",
    "turbo": "turbo",
    "large-v3": "large-v3",
}


def unload_ollama_vram():
    """Release any GPU-resident Ollama LLM before loading Whisper large-v3 so T4 VRAM stays clean."""
    try:
        ps = requests.get(f"{OLLAMA_URL}/api/ps", timeout=2)
        if ps.ok:
            for m in ps.json().get("models", []):
                name = m.get("name") or m.get("model")
                if name:
                    try:
                        requests.post(
                            f"{OLLAMA_URL}/api/generate",
                            json={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                            timeout=5,
                        )
                    except Exception:
                        pass
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_whisper_model():
    if _whisper_cache["model"] is not None:
        _whisper_cache["model"] = None
        _whisper_cache["name"] = None
        _whisper_cache["device"] = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _run_whisper_pass(
    audio_array: np.ndarray,
    model_id: str,
    device: str,
    compute_type: str,
    lang_arg,
    init_prompt: str,
    hotwords_str: str,
    target_zh: str,
    progress_cb=None,
):
    from faster_whisper import WhisperModel

    unload_whisper_model()
    audio_dur = max(float(len(audio_array)) / 16000.0, 1.0)
    engine_tag = f"{model_id}｜{device}/{compute_type}"
    if progress_cb:
        progress_cb(0.01, f"2/5 [{engine_tag}] 載入語音模型中...")

    model = WhisperModel(model_id, device=device, compute_type=compute_type)
    _whisper_cache.update({"name": model_id, "model": model, "device": device})

    sig_params = inspect.signature(model.transcribe).parameters
    transcribe_kwargs = {
        "language": lang_arg,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        "initial_prompt": init_prompt or None,
        "beam_size": 5,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
    }
    if hotwords_str and "hotwords" in sig_params:
        transcribe_kwargs["hotwords"] = hotwords_str
    transcribe_kwargs = {k: v for k, v in transcribe_kwargs.items() if k in sig_params}

    raw_segments, info = model.transcribe(audio_array, **transcribe_kwargs)
    total_dur = max(float(getattr(info, "duration", 0.0) or audio_dur), 1.0)
    detected_lang = getattr(info, "language", "unknown") or "unknown"
    print(f"🎙️ Whisper 啟動：[{engine_tag}]，長度 {format_hms(total_dur)}，偵測語言 {detected_lang}", flush=True)
    if progress_cb:
        progress_cb(0.03, f"2/5 [{engine_tag}] 轉錄中 00:00:00 / {format_hms(total_dur)} (0%)...")

    segments = []
    last_ui_ts = 0.0
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if text:
            if detected_lang.startswith("zh") or lang_arg == "zh":
                text = convert_chinese_script(text, target_zh)
            segments.append({
                "start_sec": float(seg.start),
                "end_sec": float(seg.end),
                "start": format_hms(seg.start),
                "end": format_hms(seg.end),
                "speaker": "講者",
                "text": text,
                "translation": "",
            })
        now = time.time()
        if progress_cb and (now - last_ui_ts >= 0.6 or len(segments) == 1):
            last_ui_ts = now
            frac = min(0.99, max(0.03, float(seg.end) / total_dur))
            progress_cb(
                frac,
                f"2/5 [{engine_tag}] 轉錄中 {format_hms(seg.end)} / {format_hms(total_dur)} ({int(frac * 100)}%)...",
            )

    unload_whisper_model()
    return segments, detected_lang, total_dur


def transcribe_audio(
    wav_path: str,
    model_name: str,
    source_lang: str,
    context_prompt: str,
    target_zh: str,
    file_name: str = "",
    glossary: dict | None = None,
    progress_cb=None,
):
    import torch

    preload_nvidia_cuda_libs()
    unload_ollama_vram()
    audio_array = load_wav_16k_float32(wav_path)
    if audio_array.size == 0:
        raise RuntimeError("音軌為空，請確認上傳的檔案包含有效聲音。")

    model_id = MODEL_ALIAS_MAP.get(model_name, model_name)
    # For code-switching ("zh-en"), keep language=None so Whisper doesn't force English words into Chinese phonetics
    lang_arg = None if source_lang in ("auto", "zh-en") else source_lang

    g_terms = (glossary or {}).get("terms") or []
    g_replacements = (glossary or {}).get("replacements") or []
    user_ctx = (context_prompt or "").strip()
    hotwords_str = extract_hotwords(user_ctx, file_name, extra_terms=g_terms)
    combined_hint_terms = ", ".join(dict.fromkeys(([t.strip() for t in re.split(r"[,，、;；\n]+", user_ctx) if t.strip()] + g_terms)[:25]))

    if source_lang == "zh-en":
        bilingual_hint = (
            "This is a bilingual meeting with both 繁體中文 and English. "
            "請忠實保留講者說的 English words、品牌與技術縮寫（例如 Via, SI, API, Project, OKR, Schedule），"
            "不要把英文音譯成中文字；中文部分請使用繁體中文與標點符號。"
        )
        init_prompt = f"{bilingual_hint} 關鍵詞彙：{combined_hint_terms}" if combined_hint_terms else bilingual_hint
    elif source_lang == "zh" and target_zh == "zh-TW":
        hint = "以下是繁體中文逐字稿，若講者夾雜 English 專有名詞請保留英文原字。"
        init_prompt = f"{hint} {combined_hint_terms}".strip()
    elif source_lang == "auto":
        # Neutral bilingual-safe prompt that preserves English terms without forcing Chinese-only decoding
        init_prompt = f"Keep English words and technical terms in English. {combined_hint_terms}".strip() if combined_hint_terms else ""
    else:
        init_prompt = combined_hint_terms

    has_cuda = bool(torch.cuda.is_available())
    attempts = []
    if has_cuda:
        attempts.append((model_id, "cuda", "float16"))
        attempts.append((model_id, "cuda", "int8_float16"))
        attempts.append((model_id, "cuda", "int8"))
        if model_id == "turbo":
            attempts.append(("deepdml/faster-whisper-large-v3-turbo-ct2", "cuda", "float16"))
    else:
        if progress_cb:
            progress_cb(0.0, "⚠️ 偵測不到 GPU，將以 CPU 模式轉錄（速度較慢，強烈建議切換 Colab T4 GPU）...")
        attempts.append((model_id, "cpu", "int8"))
        if model_id in ("turbo", "large-v3"):
            attempts.append(("medium", "cpu", "int8"))

    last_err = None
    for mid, dev, ctype in attempts:
        try:
            segs, lang, dur = _run_whisper_pass(
                audio_array,
                mid,
                dev,
                ctype,
                lang_arg,
                init_prompt,
                hotwords_str,
                target_zh,
                progress_cb=progress_cb,
            )
            if g_replacements:
                for seg in segs:
                    seg["text"] = apply_glossary_replacements(seg["text"], g_replacements)
            return segs, lang, dur, f"{mid} ({dev}/{ctype})"
        except Exception as exc:
            last_err = exc
            print(f"⚠️ Whisper 嘗試失敗 [{mid}｜{dev}/{ctype}]：{exc}", flush=True)
            unload_whisper_model()
            continue

    if has_cuda:
        raise RuntimeError(
            f"偵測到 T4 GPU 但 Whisper CUDA 啟動失敗（已阻止靜默退回極慢的 CPU 模式）：{last_err}\n"
            f"👉 請先重新執行「步驟 1」（自動補齊 cuDNN 9 函式庫），或重啟執行階段後重跑步驟 1 → 2A。"
        )
    raise RuntimeError(f"語音轉錄失敗：{last_err}")


# -------------------- Ollama Local LLM (Proofread, Translate & Summarize) --------------------

def check_ollama_available() -> tuple[bool, list[str]]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.ok:
            models = [m["name"] for m in r.json().get("models", [])]
            return True, models
    except Exception:
        pass
    return False, []


def ensure_ollama_model(model_name: str):
    ok, models = check_ollama_available()
    if not ok:
        raise RuntimeError("Ollama 本地服務尚未啟動，請先執行上方「步驟 1：安裝環境與啟動 Ollama」。")
    if not any(m == model_name or m.startswith(model_name + ":") for m in models):
        resp = requests.post(
            f"{OLLAMA_URL}/api/pull",
            json={"name": model_name, "stream": False},
            timeout=600,
        )
        if not resp.ok:
            raise RuntimeError(f"下載 Ollama 模型 {model_name} 失敗：{resp.text[:200]}")


def ollama_chat(prompt: str, model_name: str, system_prompt: str = "", json_mode: bool = False) -> str:
    payload = {
        "model": model_name,
        "messages": (
            ([{"role": "system", "content": system_prompt}] if system_prompt else [])
            + [{"role": "user", "content": prompt}]
        ),
        "stream": False,
        "options": {"temperature": 0.15, "num_ctx": 8192},
    }
    if json_mode:
        payload["format"] = "json"

    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
    if not resp.ok:
        raise RuntimeError(f"Ollama 推理失敗 ({resp.status_code})：{resp.text[:240]}")
    return resp.json().get("message", {}).get("content", "").strip()


def safe_parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.I)
        if m:
            return json.loads(m.group(1).strip())
        a, b = raw.find("{"), raw.rfind("}")
        if a >= 0 and b > a:
            return json.loads(raw[a : b + 1])
        raise ValueError("無法解析模型回傳的 JSON")


def proofread_bilingual_segments_ollama(
    segments: list[dict],
    target_zh: str,
    llm_model: str,
    context_prompt: str = "",
    file_name: str = "",
    glossary: dict | None = None,
    progress_cb=None,
) -> list[dict]:
    """
    Use local Ollama LLM to fix phonetic English-to-Chinese ASR errors (e.g., 密亞 -> Via)
    while strictly keeping spoken Chinese in Chinese and spoken English in English.
    """
    if not segments:
        return segments

    ensure_ollama_model(llm_model)
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文"
    batch_size = 18
    total = len(segments)
    g_terms = (glossary or {}).get("terms") or []
    g_notes = (glossary or {}).get("notes") or []
    g_replacements = (glossary or {}).get("replacements") or []
    vocab_parts = [f"檔案名稱：{file_name}"]
    if context_prompt:
        vocab_parts.append(f"本次補充專有名詞：{context_prompt}")
    if g_terms:
        vocab_parts.append(f"團隊詞彙表專有名詞（請保留正確英文／大小寫）：{', '.join(g_terms[:50])}")
    if g_notes:
        vocab_parts.append("團隊術語對照：\n" + "\n".join(f"- {n}" for n in g_notes[:30]))
    vocab_hint = "\n".join(vocab_parts) + "\n"

    sys_prompt = (
        f"你是專業的中英雙語會議逐字稿校對員。你的任務是修正語音辨識（ASR）的同音誤聽，特別是「英文單字／縮寫／品牌名被誤辨識成中文諧音字」的情況（例如 Via 被誤寫成 密亞／維亞、SI 被誤寫成 艾斯愛、API 被誤寫成 A批愛）。\n"
        f"嚴格規則：\n"
        f"1. 講者原本說中文的地方保持{zh_label}，講者原本說英文的地方保持英文原字——絕對不要把英文翻譯成中文，也不要把中文翻譯成英文！\n"
        f"2. 只修正明顯的語音誤聽、英文音譯錯誤與標點符號，不要改寫句型或刪減原意。\n"
        f"3. 僅輸出合法 JSON 物件，鍵值與輸入完全相同。"
    )

    for start_idx in range(0, total, batch_size):
        batch = segments[start_idx : start_idx + batch_size]
        if progress_cb:
            progress_cb(start_idx / total, f"正在校對中英夾雜誤聽（{start_idx + 1}–{min(start_idx + batch_size, total)} / {total} 段）...")

        items_obj = {str(i): seg["text"] for i, seg in enumerate(batch)}
        prompt = (
            f"{vocab_hint}\n"
            f"請校對以下 JSON 中每一段逐字稿（保留原本說中文為中文、說英文為英文，修正英文被音譯成中文的誤聽），"
            f"並嚴格回傳相同編號鍵值（\"0\" 到 \"{len(batch) - 1}\"）的 JSON：\n\n"
            f"{json.dumps(items_obj, ensure_ascii=False, indent=2)}"
        )
        try:
            raw = ollama_chat(prompt, model_name=llm_model, system_prompt=sys_prompt, json_mode=True)
            parsed = safe_parse_json(raw)
            for i, seg in enumerate(batch):
                val = parsed.get(str(i))
                if isinstance(val, str) and val.strip():
                    # Preserve English characters untouched while normalizing Chinese script
                    cleaned_val = convert_chinese_script(val.strip(), target_zh)
                    if g_replacements:
                        cleaned_val = apply_glossary_replacements(cleaned_val, g_replacements)
                    seg["text"] = cleaned_val
        except Exception:
            # Keep original ASR text if a batch fails to parse
            continue

    return segments


def translate_segments_ollama(
    segments: list[dict],
    target_zh: str,
    llm_model: str,
    detected_lang: str,
    glossary: dict | None = None,
    progress_cb=None,
) -> list[dict]:
    """Batch-translate non-Chinese or English-heavy segments to Chinese while keeping pure-Chinese segments fast."""
    if not segments:
        return segments

    # Identify which segments actually need LLM translation
    if detected_lang.startswith("zh"):
        indices_to_translate = [i for i, s in enumerate(segments) if has_substantial_english(s["text"])]
        for i, seg in enumerate(segments):
            if i not in indices_to_translate:
                seg["translation"] = convert_chinese_script(seg["text"], target_zh)
    else:
        indices_to_translate = list(range(len(segments)))

    if not indices_to_translate:
        return segments

    ensure_ollama_model(llm_model)
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"
    batch_size = 15
    total = len(indices_to_translate)

    g_terms = (glossary or {}).get("terms") or []
    g_notes = (glossary or {}).get("notes") or []
    glossary_block = ""
    if g_terms:
        glossary_block += f"團隊專有名詞（請保留原文或依下表翻譯）：{', '.join(g_terms[:45])}\n"
    if g_notes:
        glossary_block += "指定翻譯對照表（請嚴格遵循）：\n" + "\n".join(f"- {n}" for n in g_notes[:30]) + "\n"

    for b_start in range(0, total, batch_size):
        batch_idxs = indices_to_translate[b_start : b_start + batch_size]
        if progress_cb:
            progress_cb(b_start / total, f"正在翻譯英文段落（{b_start + 1}–{min(b_start + batch_size, total)} / {total} 段）...")

        items_obj = {str(i): segments[seg_i]["text"] for i, seg_i in enumerate(batch_idxs)}
        prompt = (
            f"{glossary_block}"
            f"請將以下 JSON 物件中每個編號對應的逐字稿，自然流暢地翻譯為「{zh_label}」（公司名、產品名與常見縮寫如 SI/API/Via 可保留英文）。\n"
            f"請嚴格回傳相同編號鍵值（\"0\" 到 \"{len(batch_idxs) - 1}\"）的 JSON 物件，不要遺漏項目。\n\n"
            f"{json.dumps(items_obj, ensure_ascii=False, indent=2)}"
        )
        try:
            raw = ollama_chat(
                prompt,
                model_name=llm_model,
                system_prompt=f"你是專業口譯與字幕翻譯員，擅長翻成自然流暢的{zh_label}。只輸出合法 JSON。",
                json_mode=True,
            )
            parsed = safe_parse_json(raw)
            for i, seg_i in enumerate(batch_idxs):
                val = parsed.get(str(i), "")
                segments[seg_i]["translation"] = convert_chinese_script(str(val).strip(), target_zh) if val else segments[seg_i]["text"]
        except Exception:
            lines_in = "\n".join(f"[{i}] {segments[seg_i]['text']}" for i, seg_i in enumerate(batch_idxs))
            raw = ollama_chat(
                f"{glossary_block}請將下列每行文字翻譯成{zh_label}，保留 [編號] 開頭，每行一句：\n\n{lines_in}",
                model_name=llm_model,
            )
            for line in raw.splitlines():
                m = re.match(r"^\[(\d+)\]\s*(.+)$", line.strip())
                if m:
                    idx = int(m.group(1))
                    if 0 <= idx < len(batch_idxs):
                        segments[batch_idxs[idx]]["translation"] = convert_chinese_script(m.group(2).strip(), target_zh)

    return segments


def summarize_meeting_ollama(
    segments: list[dict],
    target_zh: str,
    llm_model: str,
    context_prompt: str = "",
    glossary: dict | None = None,
    progress_cb=None,
) -> dict:
    ensure_ollama_model(llm_model)
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"

    g_terms = (glossary or {}).get("terms") or []
    g_notes = (glossary or {}).get("notes") or []
    glossary_ctx_parts = []
    if context_prompt:
        glossary_ctx_parts.append(f"背景與專有名詞參考：{context_prompt}")
    if g_terms:
        glossary_ctx_parts.append(f"團隊詞彙表專有名詞：{', '.join(g_terms[:50])}")
    if g_notes:
        glossary_ctx_parts.append("團隊指定術語對照：\n" + "\n".join(f"- {n}" for n in g_notes[:30]))
    ctx_block = ("\n" + "\n".join(glossary_ctx_parts) + "\n") if glossary_ctx_parts else ""

    transcript_lines = []
    for seg in segments:
        body = seg["translation"] if seg.get("translation") else seg["text"]
        transcript_lines.append(f"[{seg['start']}] {seg['speaker']}: {body}")
    full_text = "\n".join(transcript_lines)

    if len(full_text) > 12000:
        chunks = [full_text[i : i + 10000] for i in range(0, len(full_text), 10000)]
        mini_notes = []
        for idx, chunk in enumerate(chunks):
            if progress_cb:
                progress_cb(0.80 + 0.10 * (idx / len(chunks)), f"會議較長，正在分段整理重點（{idx + 1}/{len(chunks)}）...")
            note = ollama_chat(
                f"{ctx_block}請以「{zh_label}」摘錄這段會議逐字稿的重要討論（保留關鍵時間戳 [HH:MM:SS] 與英文專有名詞）、決議事項與待辦事項（含負責人與期限）：\n\n{chunk}",
                model_name=llm_model,
            )
            mini_notes.append(note)
        source_for_final = "\n\n---\n\n".join(mini_notes)
    else:
        source_for_final = full_text

    if progress_cb:
        progress_cb(0.92, "正在彙整結構化會議重點...")

    schema_hint = """{
  "title": "簡短精準的會議主題標題",
  "overview": "2到4句會議核心摘要",
  "key_discussions": [
    {"topic": "討論主題", "timestamp": "00:01:23", "points": ["重點一", "重點二"]}
  ],
  "decisions": ["明確決議一", "明確決議二"],
  "action_items": [
    {"task": "具體待辦任務", "owner": "負責人或未指定", "due": "期限或未指定", "priority": "高/中/低"}
  ]
}"""

    prompt = (
        f"請根據以下會議內容，使用「{zh_label}」整理專業會議紀錄（英文品牌、縮寫與專有名詞請保留原文），並嚴格輸出符合此結構的 JSON：\n"
        f"{schema_hint}\n{ctx_block}\n【會議內容】\n{source_for_final}"
    )

    raw = ollama_chat(
        prompt,
        model_name=llm_model,
        system_prompt=f"你是專業專案經理與會議紀錄整理專家，請只輸出合法 JSON，所有文字皆使用{zh_label}並保留英文專有名詞。",
        json_mode=True,
    )

    try:
        data = safe_parse_json(raw)
    except Exception:
        data = {
            "title": "會議紀錄",
            "overview": convert_chinese_script(raw, target_zh),
            "key_discussions": [],
            "decisions": [],
            "action_items": [],
        }

    return {
        "title": convert_chinese_script(str(data.get("title") or "會議紀錄").strip(), target_zh),
        "overview": convert_chinese_script(str(data.get("overview") or "").strip(), target_zh),
        "key_discussions": [
            {
                "topic": convert_chinese_script(str(d.get("topic") or "").strip(), target_zh),
                "timestamp": str(d.get("timestamp") or "").strip(),
                "points": [convert_chinese_script(str(p).strip(), target_zh) for p in (d.get("points") or []) if str(p).strip()],
            }
            for d in (data.get("key_discussions") or [])
            if isinstance(d, dict)
        ],
        "decisions": [
            convert_chinese_script(str(x).strip(), target_zh)
            for x in (data.get("decisions") or [])
            if str(x).strip()
        ],
        "action_items": [
            {
                "task": convert_chinese_script(str(a.get("task") or "").strip(), target_zh),
                "owner": convert_chinese_script(str(a.get("owner") or "未指定").strip(), target_zh),
                "due": convert_chinese_script(str(a.get("due") or "未指定").strip(), target_zh),
                "priority": str(a.get("priority") or "中").strip() if str(a.get("priority") or "中").strip() in ("高", "中", "低") else "中",
            }
            for a in (data.get("action_items") or [])
            if isinstance(a, dict) and str(a.get("task") or "").strip()
        ],
    }


# -------------------- Rendering & Export Builders --------------------

def render_summary_markdown(summary: dict | None) -> str:
    if not summary:
        return "（本次未勾選整理會議重點）"
    lines = [f"# {summary.get('title', '會議重點整理')}\n"]
    lines.append("## 會議摘要\n")
    lines.append((summary.get("overview") or "無") + "\n")

    lines.append("## 關鍵討論\n")
    discussions = summary.get("key_discussions") or []
    if discussions:
        for d in discussions:
            ts = f" `[{d['timestamp']}]`" if d.get("timestamp") else ""
            lines.append(f"### {d.get('topic', '討論主題')}{ts}")
            for p in d.get("points") or []:
                lines.append(f"- {p}")
            lines.append("")
    else:
        lines.append("- （無分段討論項目）\n")

    lines.append("## 決議事項\n")
    decisions = summary.get("decisions") or []
    if decisions:
        for dec in decisions:
            lines.append(f"- ✅ {dec}")
        lines.append("")
    else:
        lines.append("- （本次無明確拍板決議）\n")

    lines.append("## 待辦事項（Action Items）\n")
    actions = summary.get("action_items") or []
    if actions:
        lines.append("| 優先度 | 任務內容 | 負責人 | 期限 |")
        lines.append("| :---: | :--- | :---: | :---: |")
        for a in actions:
            lines.append(f"| {a['priority']} | {a['task']} | {a['owner']} | {a['due']} |")
        lines.append("")
    else:
        lines.append("- （本次無待辦事項）\n")

    return "\n".join(lines).strip()


def render_transcript_markdown(segments: list[dict], display_mode: str, include_speaker: bool) -> str:
    if not segments:
        return "（未偵測到語音內容）"
    has_zh = any(seg.get("translation") for seg in segments)
    lines = []
    for seg in segments:
        head = f"**[{seg['start']}] {seg['speaker']}**" if include_speaker else f"**[{seg['start']}]**"
        lines.append(head)
        if not has_zh or display_mode != "僅顯示中文":
            lines.append(seg["text"])
        if has_zh and display_mode != "僅顯示原文（中英原樣）" and seg.get("translation"):
            if display_mode == "僅顯示中文":
                lines.append(seg["translation"])
            elif seg["translation"] != seg["text"]:
                lines.append(f"> {seg['translation']}")
        lines.append("")
    return "\n".join(lines).strip()


def build_export_files(record: dict) -> list[str]:
    base = sanitize_filename(record.get("title") or record.get("file_name") or "voicenote")
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = OUTPUT_DIR / f"{base}_{ts_tag}"
    segments = record.get("segments") or []
    summary = record.get("summary")
    include_speaker = record.get("include_speaker", True)
    display_mode = record.get("display_mode", "原文＋中文對照")
    has_zh = any(seg.get("translation") for seg in segments)

    files = []

    md_parts = [
        f"# {record.get('title') or record.get('file_name')}\n",
        f"- **來源檔案**：{record.get('file_name', '')}",
        f"- **偵測語言**：{record.get('detected_lang', '')}",
        f"- **檔案長度**：{format_hms(record.get('duration_sec', 0))}",
        f"- **建立時間**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
    ]
    if summary:
        md_parts.append(render_summary_markdown(summary))
        md_parts.append("\n---\n")
    md_parts.append("## 完整逐字稿\n")
    md_parts.append(render_transcript_markdown(segments, display_mode, include_speaker))
    md_path = f"{prefix}.md"
    Path(md_path).write_text("\n".join(md_parts).strip() + "\n", encoding="utf-8-sig")
    files.append(md_path)

    txt_lines = [record.get("title") or record.get("file_name") or "會議紀錄", "=" * 40]
    if summary:
        txt_lines.append("\n【會議摘要】")
        txt_lines.append(summary.get("overview") or "")
        if summary.get("decisions"):
            txt_lines.append("\n【決議事項】")
            for i, d in enumerate(summary["decisions"], 1):
                txt_lines.append(f"{i}. {d}")
        if summary.get("action_items"):
            txt_lines.append("\n【待辦事項】")
            for a in summary["action_items"]:
                txt_lines.append(f"[ ] {a['task']}（負責人：{a['owner']}｜期限：{a['due']}｜優先度：{a['priority']}）")
        txt_lines.append("\n" + "-" * 40)
    txt_lines.append("\n【完整逐字稿】\n")
    for seg in segments:
        sp = f"{seg['speaker']}：" if include_speaker else ""
        if not has_zh or display_mode != "僅顯示中文":
            txt_lines.append(f"[{seg['start']}] {sp}{seg['text']}")
        if has_zh and display_mode != "僅顯示原文（中英原樣）" and seg.get("translation"):
            if display_mode == "僅顯示中文":
                txt_lines.append(f"[{seg['start']}] {sp}{seg['translation']}")
            elif seg["translation"] != seg["text"]:
                txt_lines.append(f"  翻譯：{seg['translation']}")
    txt_path = f"{prefix}.txt"
    Path(txt_path).write_text("\n".join(txt_lines).strip() + "\n", encoding="utf-8-sig")
    files.append(txt_path)

    def write_srt(mode: str, suffix: str):
        srt_lines = []
        for i, seg in enumerate(segments):
            st = float(seg["start_sec"])
            en = float(seg["end_sec"])
            if en <= st:
                nxt = float(segments[i + 1]["start_sec"]) if i + 1 < len(segments) else st + 4.0
                en = nxt if nxt > st else st + 4.0
            sp = f"{seg['speaker']}: " if include_speaker else ""
            if mode == "zh" and seg.get("translation"):
                body = f"{sp}{seg['translation']}"
            elif mode == "bilingual" and seg.get("translation") and seg["translation"] != seg["text"]:
                body = f"{sp}{seg['text']}\n{seg['translation']}"
            else:
                body = f"{sp}{seg['text']}"
            srt_lines.extend([str(i + 1), f"{format_srt_time(st)} --> {format_srt_time(en)}", body, ""])
        path = f"{prefix}{suffix}.srt"
        Path(path).write_text("\n".join(srt_lines), encoding="utf-8-sig")
        files.append(path)

    write_srt("orig", "_原文")
    if has_zh:
        write_srt("zh", "_中文")
        write_srt("bilingual", "_雙語")

    return files


def apply_speaker_rename_map(record: dict | None, rename_spec: str):
    if not record:
        return None, "請先完成一次轉錄後再使用講者重新命名。", "", None, ""
    mapping = {}
    for pair in re.split(r"[,，\n]+", rename_spec or ""):
        if "=" in pair:
            old, new = pair.split("=", 1)
            old, new = old.strip(), new.strip()
            if old and new:
                mapping[old] = new
    if not mapping:
        return record, "格式範例：`講者 A=王經理, 講者 B=Sarah`", render_transcript_markdown(record["segments"], record["display_mode"], record["include_speaker"]), build_export_files(record), render_summary_markdown(record.get("summary"))

    for seg in record["segments"]:
        if seg["speaker"] in mapping:
            seg["speaker"] = mapping[seg["speaker"]]
    if record.get("summary") and record["summary"].get("action_items"):
        for a in record["summary"]["action_items"]:
            if a["owner"] in mapping:
                a["owner"] = mapping[a["owner"]]

    transcript_md = render_transcript_markdown(record["segments"], record["display_mode"], record["include_speaker"])
    summary_md = render_summary_markdown(record.get("summary"))
    export_files = build_export_files(record)
    return record, f"✅ 已套用講者命名：{', '.join(f'{k} → {v}' for k, v in mapping.items())}", transcript_md, export_files, summary_md


# -------------------- Gradio UI Application --------------------

def create_app():
    import torch

    gpu_info = (
        f"⚡ GPU 已啟用：{torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else "⚠️ 目前為 CPU 模式（建議在 Colab 上方選「執行階段 → 變更執行階段類型 → T4 GPU」可提速 10 倍）"
    )
    ollama_ok, installed_models = check_ollama_available()
    default_llm = installed_models[0] if installed_models else DEFAULT_LLM_MODEL
    llm_choices = list(dict.fromkeys([default_llm, "qwen2.5:7b", "qwen2.5:3b", "gemma3:4b"]))
    init_glossary = load_team_glossary(force_refresh=True)

    def format_glossary_md(g: dict) -> str:
        preview = ", ".join(g.get("terms", [])[:12])
        preview_line = f"\n> 常用詞預覽：`{preview}`{' ...' if len(g.get('terms', [])) > 12 else ''}" if preview else ""
        return (
            f"📚 **團隊共用詞彙表（`glossary.txt`）**：{g.get('summary_text', '')}  \n"
            f"[✏️ 前往 GitHub 編輯詞彙表]({g.get('edit_url', GLOSSARY_EDIT_URL)})（改完點下方「重新同步」免重啟生效）"
            f"{preview_line}"
        )

    def reload_glossary_ui():
        g = load_team_glossary(force_refresh=True)
        return format_glossary_md(g)

    def run_pipeline(
        media_file,
        whisper_model,
        source_lang,
        context_prompt,
        enable_diarize,
        speaker_count,
        enable_proofread,
        enable_translate,
        target_zh,
        display_mode,
        enable_summary,
        llm_model,
        progress=gr.Progress(),
    ):
        if not media_file:
            return None, "⚠️ 請先上傳一個錄音檔或錄影檔！", "", "", None, ""

        file_path = resolve_uploaded_path(media_file)
        if not file_path or not os.path.exists(file_path):
            return None, "⚠️ 找不到上傳的檔案路徑，請重新上傳後再試。", "", "", None, ""

        file_name = Path(file_path).name
        t0 = time.time()
        wav_path = None
        glossary = load_team_glossary(force_refresh=False)

        try:
            progress(0.06, desc="1/5 正在抽取音軌（支援所有錄音／錄影格式）...")
            wav_path = extract_wav_16k(file_path)

            progress(0.15, desc=f"2/5 準備啟動 faster-whisper ({whisper_model})...")
            segments, detected_lang, duration_sec, used_whisper = transcribe_audio(
                wav_path,
                whisper_model,
                source_lang,
                context_prompt,
                target_zh,
                file_name=file_name,
                glossary=glossary,
                progress_cb=lambda frac, msg: progress(0.15 + 0.23 * frac, desc=msg),
            )
            if not segments:
                return None, "⚠️ 檔案中未偵測到清晰語音，請確認錄音音量或更換檔案。", "", "", None, ""

            if enable_diarize:
                progress(0.38, desc="正在分析聲紋並區分講者...")
                segments = diarize_segments_acoustic(wav_path, segments, speaker_count)

            if enable_proofread:
                progress(0.45, desc=f"3/5 正在用 {llm_model} 修正中英夾雜同音誤聽（保留英文原字）...")
                segments = proofread_bilingual_segments_ollama(
                    segments,
                    target_zh=target_zh,
                    llm_model=llm_model,
                    context_prompt=context_prompt,
                    file_name=file_name,
                    glossary=glossary,
                    progress_cb=lambda frac, msg: progress(0.45 + 0.17 * frac, desc=msg),
                )

            if enable_translate:
                progress(0.64, desc=f"4/5 正在使用本地免費模型 ({llm_model}) 翻譯英文內容...")
                segments = translate_segments_ollama(
                    segments,
                    target_zh=target_zh,
                    llm_model=llm_model,
                    detected_lang=detected_lang,
                    glossary=glossary,
                    progress_cb=lambda frac, msg: progress(0.64 + 0.14 * frac, desc=msg),
                )

            summary = None
            if enable_summary:
                progress(0.80, desc=f"5/5 正在使用本地免費模型 ({llm_model}) 整理會議重點...")
                summary = summarize_meeting_ollama(
                    segments,
                    target_zh=target_zh,
                    llm_model=llm_model,
                    context_prompt=context_prompt,
                    glossary=glossary,
                    progress_cb=lambda frac, msg: progress(frac, desc=msg),
                )

            progress(0.97, desc="正在產生 Markdown / TXT / SRT 匯出檔案...")
            title = (summary.get("title") if summary else None) or Path(file_name).stem
            record = {
                "title": title,
                "file_name": file_name,
                "detected_lang": detected_lang,
                "duration_sec": duration_sec,
                "include_speaker": enable_diarize,
                "display_mode": display_mode,
                "segments": segments,
                "summary": summary,
            }

            transcript_md = render_transcript_markdown(segments, display_mode, enable_diarize)
            summary_md = render_summary_markdown(summary)
            export_files = build_export_files(record)
            elapsed = time.time() - t0
            speakers_found = sorted({s["speaker"] for s in segments})
            rename_hint = ", ".join(f"{sp}=" for sp in speakers_found) if enable_diarize else ""

            status = (
                f"✅ 完成！耗時 **{elapsed:.1f} 秒**｜"
                f"檔案長度 **{format_hms(duration_sec)}**｜"
                f"偵測語言 **{detected_lang}**｜"
                f"語音引擎 `{used_whisper}`｜"
                f"團隊詞庫 **{len(glossary.get('terms', []))}** 詞｜"
                f"共 **{len(segments)}** 段逐字稿"
                + (f"｜偵測講者：{', '.join(speakers_found)}" if enable_diarize else "")
            )
            return record, status, transcript_md, summary_md, export_files, rename_hint

        except Exception as exc:
            err_detail = traceback.format_exc().splitlines()[-3:]
            print(traceback.format_exc())
            msg = f"❌ **處理過程發生錯誤**：`{exc}`\n\n```\n" + "\n".join(err_detail) + "\n```"
            return None, msg, "", "", None, ""
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

    theme_obj = gr.themes.Soft(primary_hue="teal", neutral_hue="stone")
    try:
        blocks_ctx = gr.Blocks(title="聲影筆記 VoiceNote Studio（免費雲端 GPU 版）", theme=theme_obj)
        launch_theme = None
    except TypeError:
        blocks_ctx = gr.Blocks(title="聲影筆記 VoiceNote Studio（免費雲端 GPU 版）")
        launch_theme = theme_obj

    with blocks_ctx as demo:
        demo._voicenote_theme = launch_theme
        record_state = gr.State(value=None)

        gr.Markdown(
            f"""
            # 🎙️ 聲影筆記 VoiceNote Studio（100% 免費開源版）
            **完全免 API 費用**：支援**中英夾雜原樣保留**（講中文寫繁中、講英文留英文）＋ **GitHub 團隊詞彙表自動同步**，搭配 Colab 本地免費 `Ollama` 修正同音誤聽、中文翻譯與結構化會議重點整理。  
            {gpu_info} ｜ Ollama 狀態：{'✅ 已連線' if ollama_ok else '⚠️ 未啟動'}
            """
        )

        with gr.Row():
            with gr.Column(scale=4):
                media_input = gr.File(
                    label="1. 上傳錄音檔或錄影檔（MP3 / WAV / M4A / MP4 / MOV / MKV / WebM 等）",
                    file_types=["audio", "video"],
                )

                with gr.Group():
                    gr.Markdown("### 2. 轉錄與團隊詞庫設定")
                    glossary_status_md = gr.Markdown(format_glossary_md(init_glossary))
                    reload_glossary_btn = gr.Button("🔄 重新同步團隊詞彙表（glossary.txt）", size="sm")
                    whisper_model = gr.Dropdown(
                        choices=["large-v3（中英夾雜最準・推薦）", "turbo（速度最快）", "medium", "small"],
                        value="large-v3（中英夾雜最準・推薦）",
                        label="語音辨識模型（中英混講強烈建議使用 large-v3）",
                    )
                    source_lang = gr.Dropdown(
                        choices=[
                            ("中英夾雜（台灣會議推薦・保留英文原字）", "zh-en"),
                            ("自動偵測", "auto"),
                            ("純中文", "zh"),
                            ("英文", "en"),
                            ("日文", "ja"),
                            ("韓文", "ko"),
                            ("粵語", "yue"),
                        ],
                        value="zh-en",
                        label="原始語音語言模式",
                    )
                    context_prompt = gr.Textbox(
                        label="✨ 本次會議額外補充詞彙（會與團隊 glossary.txt 自動合併！）",
                        placeholder="例：王經理, 專案代號X（常用詞直接加到 GitHub glossary.txt 就不用每次重打）",
                        lines=2,
                    )
                    enable_proofread = gr.Checkbox(
                        value=True,
                        label="AI 智慧修正中英夾雜誤聽（修正如 密亞→Via，保留說英文為英文）",
                    )
                    enable_diarize = gr.Checkbox(value=True, label="加上時間戳記與講者區分（免 Token 聲紋分群）")
                    speaker_count = gr.Dropdown(
                        choices=[("自動偵測 (2–5人)", "auto"), ("1 人", "1"), ("2 人", "2"), ("3 人", "3"), ("4 人", "4"), ("5 人", "5")],
                        value="auto",
                        label="講者人數設定",
                    )

                with gr.Group():
                    gr.Markdown("### 3. 翻譯與會議重點（本地免費 LLM）")
                    enable_translate = gr.Checkbox(
                        value=False,
                        label="額外翻譯英文段落成中文（若只想中英原樣呈現請勿勾選）",
                    )
                    target_zh = gr.Radio(
                        choices=[("繁體中文（台灣慣用語）", "zh-TW"), ("簡體中文", "zh-CN")],
                        value="zh-TW",
                        label="中文語體",
                    )
                    display_mode = gr.Radio(
                        choices=["原文＋中文對照", "僅顯示原文（中英原樣）", "僅顯示中文"],
                        value="原文＋中文對照",
                        label="逐字稿顯示方式",
                    )
                    enable_summary = gr.Checkbox(
                        value=True,
                        label="整理會議重點（摘要、關鍵討論、決議事項、待辦清單）",
                    )
                    llm_model = gr.Dropdown(
                        choices=llm_choices,
                        value=default_llm,
                        allow_custom_value=True,
                        label="本地校對／翻譯／摘要模型（免費）",
                    )

                run_btn = gr.Button("✨ 開始免費轉錄與分析", variant="primary", size="lg")

            with gr.Column(scale=7):
                status_md = gr.Markdown("上傳檔案並點左側「開始免費轉錄與分析」即可開始。")

                with gr.Tabs():
                    with gr.Tab("📝 完整逐字稿"):
                        transcript_out = gr.Markdown()
                        with gr.Accordion("🏷️ 批次重新命名講者（改名後自動更新匯出檔案）", open=False):
                            rename_input = gr.Textbox(
                                label="輸入對應名稱（以逗號分隔）",
                                placeholder="例：講者 A=王經理, 講者 B=Sarah",
                            )
                            rename_btn = gr.Button("套用講者改名並更新下載檔", size="sm")

                    with gr.Tab("📋 會議重點整理"):
                        summary_out = gr.Markdown()

                    with gr.Tab("⬇️ 匯出下載（MD / TXT / SRT）"):
                        gr.Markdown("可直接下載 **Markdown (`.md`)**、**純文字 (`.txt`)**，以及 **原文／中文／雙語 `.srt` 字幕檔**：")
                        export_files_out = gr.Files(label="可下載檔案清單")

        reload_glossary_btn.click(
            fn=reload_glossary_ui,
            inputs=[],
            outputs=[glossary_status_md],
        )

        run_btn.click(
            fn=run_pipeline,
            inputs=[
                media_input,
                whisper_model,
                source_lang,
                context_prompt,
                enable_diarize,
                speaker_count,
                enable_proofread,
                enable_translate,
                target_zh,
                display_mode,
                enable_summary,
                llm_model,
            ],
            outputs=[
                record_state,
                status_md,
                transcript_out,
                summary_out,
                export_files_out,
                rename_input,
            ],
        )

        rename_btn.click(
            fn=apply_speaker_rename_map,
            inputs=[record_state, rename_input],
            outputs=[record_state, status_md, transcript_out, export_files_out, summary_out],
        )

    return demo


if __name__ == "__main__":
    app = create_app()
    launch_kwargs = {"share": True, "debug": False, "show_error": True}
    if getattr(app, "_voicenote_theme", None) is not None:
        launch_kwargs["theme"] = app._voicenote_theme
    app.queue().launch(**launch_kwargs)
