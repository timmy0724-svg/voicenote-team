"""
聲影筆記 Teams 即時翻譯伺服器 — Google Colab 免費 GPU 版（$0 API 費用）
結合 faster-whisper (turbo, 常駐 GPU) + Ollama (Qwen2.5, 常駐 GPU) + FastAPI + Cloudflare Quick Tunnel
內建：
  - Teams 風格「即時滾動修正模式（Rolling Partial → Final）」：邊講邊動態改寫字幕與翻譯，停頓自動定稿
  - 多人會議防混亂模式：自適應快速切句（微停頓即換行）、低信心／跳針雜訊過濾、隔離跨講者上下文污染、插話專用口譯提示
  - 啟動時同步預熱 Whisper + Ollama 進 GPU 並驗證實際 VRAM 狀態 + Cloudflare 網址就緒確認
  - 單通道智慧防塞車（Backpressure）與超時保護，徹底杜絕排隊 6、7
  - 支援免安裝 Chrome/Edge 兩行置頂子母字幕視窗 與 Windows 原生 WASAPI 工具
"""

import ctypes
import glob
import inspect
import io
import json
import os
import re
import site
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from opencc import OpenCC

# -------------------- Configuration --------------------

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = os.environ.get("VOICENOTE_OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_WHISPER_MODEL = os.environ.get("VOICENOTE_LIVE_WHISPER", "turbo")
GLOSSARY_URL = os.environ.get(
    "VOICENOTE_GLOSSARY_URL",
    "https://raw.githubusercontent.com/timmy0724-svg/voicenote-team/main/glossary.txt",
)
GLOSSARY_EDIT_URL = os.environ.get(
    "VOICENOTE_GLOSSARY_EDIT_URL",
    "https://github.com/timmy0724-svg/voicenote-team/edit/main/glossary.txt",
)

cc_s2twp = OpenCC("s2twp")
cc_tw2s = OpenCC("tw2s")

_gpu_lock = threading.Lock()
_whisper_state = {"model": None, "name": None, "device": "未載入"}
_runtime_diag = {"gpu_name": "偵測中", "has_cuda": False, "ollama_device": "未預熱"}
_cuda_preloaded = False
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
    loaded_from = "尚未載入"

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
                    loaded_from = f"本地 ({p.name})"
                    break
                except Exception:
                    pass

    parsed = parse_glossary_text(raw_text)
    loaded_at = time.strftime("%H:%M:%S")
    n_t = len(parsed["terms"])
    n_r = len(parsed["replacements"])
    n_n = len(parsed["notes"])
    if n_t or n_r or n_n:
        summary = f"已同步 {n_t} 詞 · {n_r} 條糾正 · {n_n} 條翻法（{loaded_at}）"
    else:
        summary = f"未載入詞彙（{loaded_from}）"

    parsed.update({
        "loaded_from": loaded_from,
        "loaded_at": loaded_at,
        "summary_text": summary,
        "edit_url": GLOSSARY_EDIT_URL,
    })
    _glossary_cache = parsed
    return parsed


def merge_live_hotwords(user_hotwords: str, glossary_terms: list[str], limit: int = 30) -> tuple[str, str]:
    """Merge per-session hotwords with team glossary terms. Returns (space_sep_for_whisper, comma_sep_for_prompt)."""
    tokens = []
    if user_hotwords:
        for item in re.split(r"[,，、;；\n]+", user_hotwords):
            c = item.strip()
            if c and len(c) <= 40:
                tokens.append(c)
    for item in glossary_terms or []:
        c = (item or "").strip()
        if c and len(c) <= 40:
            tokens.append(c)
    seen = set()
    uniq = []
    for t in tokens:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(t)
    sliced = uniq[:limit]
    return " ".join(sliced), ", ".join(sliced[:20])


def select_relevant_glossary_notes(text: str, notes: list[str], is_partial: bool) -> list[str]:
    """Keep live prompt compact by prioritizing glossary notes whose term appears in the current utterance."""
    if not notes:
        return []
    low = (text or "").lower()
    matched = []
    others = []
    for n in notes:
        lhs = n.split("=", 1)[0].strip().lower()
        if lhs and lhs in low:
            matched.append(n)
        else:
            others.append(n)
    if is_partial:
        return matched[:8]
    return (matched + others)[:14]

HALLUCINATION_PATTERNS = [
    r"^(thank you\.?|thanks for watching\.?|bye\.?|you\.?|okay\.?|yeah\.?|uh\.?|um\.?)$",
    r"^(請不吝點讚|感謝觀看|謝謝收看|字幕由|訂閱頻道|謝謝大家觀看|支持明鏡|amara\.org)",
    r"^[\s\.,!\?。，！？…~\-]+$",
]


def preload_nvidia_cuda_libs():
    global _cuda_preloaded
    if _cuda_preloaded:
        return
    _cuda_preloaded = True
    try:
        roots = list(site.getsitepackages())
        try:
            user_site = site.getusersitepackages()
            if user_site:
                roots.append(user_site)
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

        for r in roots:
            for sub in ("nvidia/cudnn/lib", "nvidia/cublas/lib", "nvidia/cuda_runtime/lib", "torch/lib"):
                d = os.path.join(r, sub)
                if os.path.isdir(d):
                    lib_dirs.append(d)

        for sys_dir in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib", "/usr/local/lib", "/usr/lib/x86_64-linux-gnu"):
            if os.path.isdir(sys_dir):
                lib_dirs.append(sys_dir)

        lib_dirs = list(dict.fromkeys(lib_dirs))
        if lib_dirs:
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur] if cur else []))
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
                for pat in patterns:
                    for so_path in sorted(glob.glob(os.path.join(d, pat))):
                        real = os.path.realpath(so_path)
                        if real in seen_so:
                            continue
                        seen_so.add(real)
                        try:
                            ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass
    except Exception:
        pass


def convert_zh(text: str, target_zh: str) -> str:
    if not text:
        return ""
    return cc_tw2s.convert(text) if target_zh == "zh-CN" else cc_s2twp.convert(text)


def is_hallucination(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    for pat in HALLUCINATION_PATTERNS:
        if re.search(pat, t, re.I):
            return True
    return False


def dedupe_stutter(text: str) -> str:
    """Clean repeated phrase loops caused by overlapping voices (e.g. 'we need we need we need')."""
    if not text:
        return ""
    # Collapse 3+ repeated short Chinese/English phrases
    cleaned = re.sub(r"(\b[\w']+(?:\s+[\w']+){0,3}\b)(?:\s*,?\s*\1){2,}", r"\1", text, flags=re.I)
    cleaned = re.sub(r"([\u4e00-\u9fff]{2,6})(?:[，,\s]*\1){2,}", r"\1", cleaned)
    return cleaned.strip()


def filter_reliable_segments(raw_segs, multi_speaker: bool) -> tuple[str, bool]:
    """
    Filter out low-confidence, silence, or hallucination-loop Whisper segments
    common during simultaneous multi-speaker crosstalk.
    Returns (cleaned_text, is_high_confidence).
    """
    logprob_floor = -1.05 if multi_speaker else -1.25
    kept_texts = []
    kept_logprobs = []

    for seg in raw_segs:
        txt = (getattr(seg, "text", "") or "").strip()
        if not txt:
            continue
        no_speech = getattr(seg, "no_speech_prob", None)
        avg_lp = getattr(seg, "avg_logprob", None)
        comp_ratio = getattr(seg, "compression_ratio", None)

        if no_speech is not None and no_speech > 0.72:
            continue
        if comp_ratio is not None and comp_ratio > 2.2:
            continue
        if avg_lp is not None and avg_lp < logprob_floor:
            continue

        kept_texts.append(txt)
        if avg_lp is not None:
            kept_logprobs.append(float(avg_lp))

    merged = dedupe_stutter(" ".join(kept_texts).strip())
    if not merged or is_hallucination(merged):
        return "", False

    mean_lp = (sum(kept_logprobs) / len(kept_logprobs)) if kept_logprobs else -0.5
    high_conf = mean_lp > -0.75 and len(merged) >= 4
    return merged, high_conf


def decode_wav_bytes_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes directly with stdlib wave (bypassing PyAV completely)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and audio.size > 0:
        new_len = int(round(audio.size * 16000 / sr))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = 16000
    return audio, sr


def get_live_whisper(model_name: str = DEFAULT_WHISPER_MODEL, force_cpu: bool = False):
    """Keep Whisper warm in GPU VRAM for sub-second live caption latency."""
    import torch
    from faster_whisper import WhisperModel

    preload_nvidia_cuda_libs()
    _runtime_diag["has_cuda"] = bool(torch.cuda.is_available())
    _runtime_diag["gpu_name"] = torch.cuda.get_device_name(0) if _runtime_diag["has_cuda"] else "CPU"

    if (
        not force_cpu
        and _whisper_state["model"] is not None
        and _whisper_state["name"] == model_name
    ):
        return _whisper_state["model"], _whisper_state["device"]

    attempts = []
    if _runtime_diag["has_cuda"] and not force_cpu:
        attempts.append((model_name, "cuda", "int8_float16"))
        attempts.append((model_name, "cuda", "float16"))
    attempts.append((model_name, "cpu", "int8"))

    last_err = None
    for mid, dev, ctype in attempts:
        try:
            m = WhisperModel(mid, device=dev, compute_type=ctype)
            _whisper_state.update({"model": m, "name": model_name, "device": f"{dev}/{ctype}"})
            return m, f"{dev}/{ctype}"
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"載入即時 Whisper 模型失敗：{last_err}")


def warm_up_ollama(llm_model: str) -> str:
    """Pre-load Ollama model into GPU VRAM at startup and inspect /api/ps for VRAM confirmation."""
    try:
        requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": llm_model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": 1, "num_ctx": 2048},
            },
            timeout=90,
        )
        ps = requests.get(f"{OLLAMA_URL}/api/ps", timeout=5)
        if ps.ok:
            for m in ps.json().get("models", []):
                vram = int(m.get("size_vram", 0) or 0)
                total = int(m.get("size", 0) or 0)
                if vram > 0:
                    pct = int(round((vram / max(total, vram)) * 100))
                    status = f"GPU ({vram / (1024**3):.1f} GB / {pct}%)"
                    _runtime_diag["ollama_device"] = status
                    return status
                _runtime_diag["ollama_device"] = "CPU（未吃到顯卡！）"
                return "CPU（未吃到顯卡！）"
    except Exception as exc:
        _runtime_diag["ollama_device"] = f"預熱失敗 ({exc})"
        return _runtime_diag["ollama_device"]
    _runtime_diag["ollama_device"] = "已就緒"
    return "已就緒"


def ollama_translate_line(
    text: str,
    target_zh: str,
    llm_model: str,
    hotwords: str = "",
    prev_context: str = "",
    is_partial: bool = False,
    multi_speaker: bool = True,
    glossary_notes: list[str] | None = None,
) -> str:
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"
    multi_rule = (
        "若原文有多人插話或語句跳躍，請優先翻出清晰主語意，不同人的發言用「／」分隔，忽略重複雜訊、不要硬拼。"
        if multi_speaker
        else ""
    )
    notes_str = "；".join(glossary_notes[:12]) if glossary_notes else ""

    if is_partial:
        hw_note = f"保留英文：{hotwords}。" if hotwords else ""
        gn_note = f"術語：{notes_str}。" if notes_str else ""
        prompt = f"{hw_note}{gn_note}{multi_rule}直接口譯成{zh_label}（只輸出譯文，不加引號或解說）：{text}"
        num_predict = 120
        timeout_sec = 12
    else:
        ctx_note = f"前文：{prev_context[-100:]}\n" if (prev_context and not multi_speaker) else ""
        hw_note = f"專有名詞保留英文：{hotwords}\n" if hotwords else ""
        gn_note = f"指定術語翻法：{notes_str}\n" if notes_str else ""
        prompt = (
            f"{hw_note}{gn_note}{ctx_note}"
            f"翻成自然精準的「{zh_label}」，只輸出譯文本身，不要引號或解說，公司與縮寫（如 Via, SI, API）保留英文。{multi_rule}\n"
            f"原文：{text}"
        )
        num_predict = 180
        timeout_sec = 22

    payload = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": f"你是極速同步口譯員，只輸出精準流暢的{zh_label}。"},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.05 if is_partial else 0.1, "num_ctx": 2048, "num_predict": num_predict},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout_sec)
    if not resp.ok:
        return ""
    out = resp.json().get("message", {}).get("content", "").strip()
    out = re.sub(r"^(翻譯|譯文|中文)[:：]\s*", "", out).strip()
    return convert_zh(out, target_zh)


def ollama_summarize_live(
    lines: list[dict],
    target_zh: str,
    llm_model: str,
    hotwords: str = "",
    glossary_notes: list[str] | None = None,
) -> str:
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"
    formatted = "\n".join(
        f"[{item.get('time', '')}] {item.get('original', '')}"
        + (f" （譯：{item.get('translation', '')}）" if item.get("translation") and item.get("translation") != item.get("original") else "")
        for item in lines
    )
    if len(formatted) > 14000:
        formatted = formatted[-14000:]
    hw_note = f"專有名詞參考：{hotwords}\n" if hotwords else ""
    gn_note = (
        "團隊指定術語對照：\n" + "\n".join(f"- {n}" for n in glossary_notes[:30]) + "\n"
        if glossary_notes
        else ""
    )
    prompt = (
        f"{hw_note}{gn_note}請根據以下 Teams 即時會議紀錄，以「{zh_label}」整理成 Markdown 會議重點，固定包含這 4 個區塊：\n"
        f"1. ## 會議摘要（2–4 句）\n"
        f"2. ## 關鍵討論（分點整理並標註時間）\n"
        f"3. ## 決議事項\n"
        f"4. ## 待辦事項 Action Items（含負責人與期限）\n\n"
        f"【會議逐字紀錄】\n{formatted}"
    )
    payload = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": f"你是專業會議紀錄整理專家，使用{zh_label}輸出清晰 Markdown，並保留英文專有名詞。"},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=180)
    if not resp.ok:
        raise RuntimeError(f"Ollama 摘要失敗 ({resp.status_code})：{resp.text[:200]}")
    return convert_zh(resp.json().get("message", {}).get("content", "").strip(), target_zh)


# -------------------- Zero-Install Browser Live Caption UI --------------------

LIVE_HTML = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>聲影筆記 — Teams 即時滾動翻譯字幕</title>
  <style>
    :root {
      --bg: #111214;
      --surface: #1a1c20;
      --subtle: #24272d;
      --border: #31353e;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #14b8a6;
      --accent-hover: #2dd4bf;
      --accent-fg: #042f2e;
      --danger: #ef4444;
      --success: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "Noto Sans TC", "Segoe UI", -apple-system, sans-serif;
      font-size: 14px;
      line-height: 1.55;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(26, 28, 32, 0.94);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
    .dot.live { background: var(--danger); box-shadow: 0 0 10px var(--danger); animation: pulse 1.2s infinite; }
    .dot.ok { background: var(--success); }
    .dot.warn { background: var(--warn); }
    @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.35; } }
    h1 { margin: 0; font-size: 16px; font-weight: 700; }
    .sub { font-size: 12px; color: var(--muted); }
    .warn-banner {
      background: rgba(239, 68, 68, 0.16);
      border-bottom: 1px solid rgba(239, 68, 68, 0.45);
      color: #fecaca;
      padding: 10px 20px;
      font-size: 13px;
      text-align: center;
    }
    .btn {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 8px 13px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--subtle);
      color: var(--text); font-size: 13px; font-weight: 500; cursor: pointer;
    }
    .btn:hover:not(:disabled) { border-color: var(--accent); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: var(--accent); color: var(--accent-fg); border-color: transparent; font-weight: 700; }
    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-danger { background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(239,68,68,0.4); }
    .wrap {
      max-width: 1180px; margin: 0 auto; padding: 18px 20px 36px;
      display: grid; grid-template-columns: 345px minmax(0, 1fr); gap: 18px;
    }
    @media (max-width: 860px) { .wrap { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; overflow: hidden;
    }
    .card-h {
      padding: 12px 16px; border-bottom: 1px solid var(--border);
      font-weight: 600; font-size: 13.5px; display: flex; justify-content: space-between; align-items: center;
    }
    .card-b { padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; }
    label.field { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
    select, input[type="text"] {
      width: 100%; padding: 8px 10px; border-radius: 7px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 13px;
    }
    .row-chk { display: flex; align-items: flex-start; gap: 8px; font-size: 13px; cursor: pointer; }
    .row-chk input { margin-top: 3px; }
    .inline-hint { font-size: 11.5px; color: #fcd34d; line-height: 1.45; }
    .meter-wrap { position: relative; height: 9px; border-radius: 99px; background: var(--bg); overflow: hidden; }
    .meter-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.08s linear; }
    .meter-gate { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--warn); }
    .tip-box {
      padding: 10px 12px; border-radius: 8px; background: rgba(20,184,166,0.1);
      border: 1px solid rgba(20,184,166,0.3); font-size: 12px; color: #ccfbf1; line-height: 1.55;
    }
    .live-banner {
      padding: 16px 20px; background: #0b0c0e; border-bottom: 1px solid var(--border);
      min-height: 138px; display: flex; flex-direction: column; justify-content: center; gap: 6px;
    }
    .prev-line {
      font-size: 13px; color: #64748b; padding-bottom: 6px; border-bottom: 1px dashed #1f242c;
      min-height: 20px;
    }
    .live-badge-row { display: flex; align-items: center; gap: 8px; font-size: 11.5px; color: var(--muted); }
    .pill {
      display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 99px;
      font-size: 11px; font-weight: 600; background: rgba(20,184,166,0.16); color: #5eead4;
    }
    .pill.draft { background: rgba(245,158,11,0.18); color: #fcd34d; }
    .live-orig { font-size: 15px; color: #cbd5e1; }
    .live-zh { font-size: 22px; font-weight: 700; color: #5eead4; line-height: 1.4; }
    .live-zh.draft { color: #99f6e4; }
    .cursor { display: inline-block; width: 7px; height: 18px; background: #5eead4; margin-left: 4px; vertical-align: middle; animation: pulse 0.9s infinite; }
    .feed {
      padding: 14px 18px; max-height: 510px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 10px;
    }
    .item {
      padding: 10px 13px; border-radius: 9px; background: var(--subtle);
      border: 1px solid var(--border);
    }
    .item.draft-card {
      border-style: dashed;
      border-color: rgba(20, 184, 166, 0.65);
      background: rgba(20, 184, 166, 0.08);
    }
    .item-meta { font-size: 11.5px; color: var(--muted); font-family: monospace; margin-bottom: 4px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
    .item-orig { font-size: 13.5px; color: #e2e8f0; }
    .item-zh { font-size: 15.5px; font-weight: 600; color: #5eead4; margin-top: 4px; }
    .summary-box {
      padding: 14px 18px; border-top: 1px solid var(--border); background: #14161a;
      white-space: pre-wrap; font-size: 13.5px; line-height: 1.65;
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <div id="cpu-warn-banner" class="warn-banner hidden"></div>

  <header>
    <div class="brand">
      <span id="status-dot" class="dot ok"></span>
      <div>
        <h1>聲影筆記 — Teams 即時滾動翻譯字幕（多人會議防混亂版）</h1>
        <div id="status-sub" class="sub">正在檢查 Colab GPU 與模型狀態...</div>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button id="btn-pip" class="btn" type="button" title="彈出可置頂在 Teams 畫面上的兩行浮動字幕視窗">📌 彈出置頂浮動字幕</button>
      <button id="btn-summary" class="btn" type="button">📋 產生會議重點</button>
      <button id="btn-export-md" class="btn" type="button">匯出 .md</button>
      <button id="btn-export-srt" class="btn" type="button">匯出 .srt</button>
      <button id="btn-clear" class="btn" type="button">清空</button>
    </div>
  </header>

  <main class="wrap">
    <aside class="card">
      <div class="card-h">
        <span>音訊擷取與多人防亂設定</span>
        <span id="latency-badge" class="sub">-- ms</span>
      </div>
      <div class="card-b">
        <div class="tip-box">
          <strong>Windows 擷取 Teams 桌面版聲音步驟：</strong><br>
          1. 點下方「開始擷取 Teams 聲音」<br>
          2. 選 <strong>「整個螢幕 (Entire Screen)」</strong><br>
          3. <strong>務必勾選左下角「同時分享系統音訊」</strong> → 按分享<br>
          （說話時每 ~1 秒原地動態改寫，多人插話自動快速切句）
        </div>

        <button id="btn-start" class="btn btn-primary" type="button" style="justify-content:center; padding:11px;">
          🎧 開始擷取 Teams 聲音（即時滾動翻譯）
        </button>
        <button id="btn-stop" class="btn btn-danger hidden" type="button" style="justify-content:center; padding:11px;">
          ⏹ 停止即時翻譯
        </button>

        <div>
          <div style="display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:4px;">
            <span>即時音量（橘線為收音門檻）</span>
            <span id="vad-state">待機中</span>
          </div>
          <div class="meter-wrap">
            <div id="meter-fill" class="meter-fill"></div>
            <div id="meter-gate" class="meter-gate" style="left:10%;"></div>
          </div>
        </div>

        <label class="row-chk">
          <input id="chk-multi" type="checkbox" checked />
          <span><strong>👥 多人會議防混亂模式（推薦）</strong><br><span class="sub">微停頓快速切句、過濾重疊亂碼、隔離跨人上下文污染</span></span>
        </label>

        <label class="field">
          字幕更新模式
          <select id="sel-mode">
            <option value="streaming" selected>✨ 即時滾動修正（類 Teams・每 ~1 秒動態改寫）</option>
            <option value="sentence">逐句定稿模式（最穩定・講完停頓才翻）</option>
          </select>
        </label>

        <label class="field">
          對方主要語言
          <select id="sel-lang">
            <option value="auto" selected>自動偵測（中英日韓皆可）</option>
            <option value="en">英文（English → 繁中・多人英文會議推薦鎖定）</option>
            <option value="ja">日文（日本語 → 繁中）</option>
            <option value="ko">韓文（한국어 → 繁中）</option>
            <option value="zh">中英夾雜（保留原字）</option>
          </select>
        </label>
        <div id="lang-lock-hint" class="inline-hint">💡 多人容易搶話時，若已知會議主要是英文，建議上方直接改選「英文」，可防止插話瞬間誤跳成其他語言亂碼。</div>

        <label class="field">
          收音抗底噪門檻（沒人說話時橘線若一直被超過請調高）
          <select id="sel-gate">
            <option value="0.008">高靈敏（安靜耳機環境）</option>
            <option value="0.015" selected>標準抗底噪（推薦）</option>
            <option value="0.028">強抗底噪（喇叭外放／較嘈雜）</option>
          </select>
        </label>

        <label class="row-chk">
          <input id="chk-mic" type="checkbox" />
          <span>同時收錄我的麥克風（雙向都翻）</span>
        </label>

        <label class="field">
          翻譯目標中文
          <select id="sel-zh">
            <option value="zh-TW" selected>繁體中文（台灣慣用語）</option>
            <option value="zh-CN">簡體中文</option>
          </select>
        </label>

        <label class="row-chk">
          <input id="chk-translate" type="checkbox" checked />
          <span>即時翻譯成中文（關閉則僅顯示原文）</span>
        </label>

        <label class="field">
          本次額外詞彙提示（會與團隊 glossary.txt 自動合併）
          <input id="inp-hotwords" type="text" placeholder="例：專案代號X, 講者人名" />
        </label>

        <div class="tip-box" style="background:rgba(59,130,246,0.09); border-color:rgba(96,165,250,0.32); color:#dbeafe;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:4px;">
            <strong>📚 團隊共用詞庫 (glossary.txt)</strong>
            <button id="btn-reload-glossary" class="btn" type="button" style="padding:3px 8px; font-size:11.5px;">🔄 重新同步</button>
          </div>
          <div id="glossary-status" style="font-size:11.5px; color:#bfdbfe;">正在讀取團隊詞彙表...</div>
          <div style="margin-top:4px; font-size:11.5px;">
            <a id="glossary-edit-link" href="https://github.com/timmy0724-svg/voicenote-team/edit/main/glossary.txt" target="_blank" rel="noopener" style="color:#5eead4; text-decoration:underline;">✏️ 前往 GitHub 編輯詞彙表</a>（改完點「重新同步」免重啟生效）
          </div>
        </div>

        <label class="field">
          單句最長換行秒數（多人模式會自動縮短至 5 秒內切句）
          <select id="sel-chunk">
            <option value="5.0">快速換行（5 秒）</option>
            <option value="8.0" selected>標準換行（8 秒）</option>
            <option value="11.0">長句模式（11 秒）</option>
          </select>
        </label>
      </div>
    </aside>

    <section class="card">
      <div class="live-banner">
        <div id="prev-line" class="prev-line"></div>
        <div class="live-badge-row">
          <span id="live-pill" class="pill">待機中</span>
          <span id="live-diag"></span>
        </div>
        <div id="live-orig" class="live-orig">等待開始擷取 Teams 會議聲音...</div>
        <div id="live-zh" class="live-zh">點擊左側按鈕後，這裡與置頂浮動視窗會邊聽邊動態改寫繁體中文翻譯</div>
      </div>

      <div id="feed" class="feed"></div>
      <div id="summary-box" class="summary-box hidden"></div>
    </section>
  </main>

  <script>
    (() => {
      const TARGET_SR = 16000;
      const PARTIAL_STEP_SEC = 0.85;
      const MAX_BUFFER_SEC = 13.0;

      let running = false;
      let audioCtx = null;
      let streams = [];
      let processor = null;
      let pcmChunks = [];
      let bufferedSamples = 0;
      let lastPartialSentSamples = 0;
      let silenceMs = 0;
      let hasSpeech = false;
      let inFlight = false;
      let utteranceId = 1;
      let utteranceStartSec = 0;
      let lastDraftText = "";
      let lastDraftZh = "";
      let prevFinalDisplay = "";
      let prevContext = "";
      let startTimeMs = 0;
      let records = [];
      let pipWin = null;
      let hwSummary = "";

      const $ = (id) => document.getElementById(id);

      function updateGateMarker() {
        const gate = parseFloat($("sel-gate").value || "0.015");
        const pct = Math.min(95, Math.max(3, Math.round(gate * 650)));
        $("meter-gate").style.left = `${pct}%`;
      }
      $("sel-gate").addEventListener("change", updateGateMarker);
      updateGateMarker();

      function updateLangHint() {
        const show = $("chk-multi").checked && $("sel-lang").value === "auto";
        $("lang-lock-hint").classList.toggle("hidden", !show);
      }
      $("chk-multi").addEventListener("change", updateLangHint);
      $("sel-lang").addEventListener("change", updateLangHint);
      updateLangHint();

      function renderGlossaryInfo(g) {
        if (!g) return;
        const preview = (g.terms_preview || []).length ? `｜詞彙：${g.terms_preview.join(", ")}` : "";
        $("glossary-status").textContent = `${g.summary || "已同步"}${preview}`;
        if (g.edit_url) $("glossary-edit-link").href = g.edit_url;
      }

      async function loadGlossaryStatus(forceReload = false) {
        const btn = $("btn-reload-glossary");
        if (forceReload) {
          btn.disabled = true;
          btn.textContent = "同步中...";
        }
        try {
          const res = await fetch(forceReload ? "/api/reload_glossary" : "/api/glossary", {
            method: forceReload ? "POST" : "GET",
          });
          if (res.ok) renderGlossaryInfo(await res.json());
        } catch {
          $("glossary-status").textContent = "無法讀取詞庫狀態";
        } finally {
          if (forceReload) {
            btn.disabled = false;
            btn.textContent = "🔄 重新同步";
          }
        }
      }
      $("btn-reload-glossary").addEventListener("click", () => loadGlossaryStatus(true));
      loadGlossaryStatus(false);

      async function checkHealth() {
        try {
          const res = await fetch("/api/health");
          if (!res.ok) return;
          const h = await res.json();
          hwSummary = `${h.gpu_name} ｜ Whisper: ${h.whisper_device} ｜ Ollama: ${h.ollama_device}`;
          $("status-sub").textContent = `就緒・${hwSummary}`;
          const isCpu = !h.has_cuda || String(h.whisper_device).includes("cpu") || String(h.ollama_device).includes("CPU");
          if (isCpu) {
            const banner = $("cpu-warn-banner");
            banner.textContent = `⚠️ 偵測到您的 Colab 部分引擎正在使用 CPU（${hwSummary}），即時滾動翻譯會變慢！請回 Colab 切換 T4 GPU 後重跑步驟 1 與 2B。`;
            banner.classList.remove("hidden");
            $("status-dot").className = "dot warn";
          }
        } catch {
          $("status-sub").textContent = "已連線至 Colab 即時翻譯伺服器";
        }
      }
      checkHealth();

      function fmtClock(sec) {
        const s = Math.max(0, Math.floor(sec));
        const h = String(Math.floor(s / 3600)).padStart(2, "0");
        const m = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
        const r = String(s % 60).padStart(2, "0");
        return `${h}:${m}:${r}`;
      }

      function fmtSrt(sec) {
        const msTot = Math.max(0, Math.round(sec * 1000));
        const ms = String(msTot % 1000).padStart(3, "0");
        const sTot = Math.floor(msTot / 1000);
        const s = String(sTot % 60).padStart(2, "0");
        const mTot = Math.floor(sTot / 60);
        const m = String(mTot % 60).padStart(2, "0");
        const h = String(Math.floor(mTot / 60)).padStart(2, "0");
        return `${h}:${m}:${s},${ms}`;
      }

      function downsampleBuffer(buf, inSr, outSr) {
        if (inSr === outSr) return buf;
        const ratio = inSr / outSr;
        const newLen = Math.round(buf.length / ratio);
        const result = new Float32Array(newLen);
        for (let i = 0; i < newLen; i++) {
          const idx = i * ratio;
          const lo = Math.floor(idx);
          const hi = Math.min(lo + 1, buf.length - 1);
          const frac = idx - lo;
          result[i] = buf[lo] * (1 - frac) + buf[hi] * frac;
        }
        return result;
      }

      function encodeWav16k(floatChunks) {
        let totalLen = 0;
        for (const c of floatChunks) totalLen += c.length;
        const buf = new ArrayBuffer(44 + totalLen * 2);
        const view = new DataView(buf);
        const ws = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
        ws(0, "RIFF"); view.setUint32(4, 36 + totalLen * 2, true);
        ws(8, "WAVE"); ws(12, "fmt "); view.setUint32(16, 16, true);
        view.setUint16(20, 1, true); view.setUint16(22, 1, true);
        view.setUint32(24, TARGET_SR, true); view.setUint32(28, TARGET_SR * 2, true);
        view.setUint16(32, 2, true); view.setUint16(34, 16, true);
        ws(36, "data"); view.setUint32(40, totalLen * 2, true);
        let offset = 44;
        for (const c of floatChunks) {
          for (let i = 0; i < c.length; i++) {
            const s = Math.max(-1, Math.min(1, c[i]));
            view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
            offset += 2;
          }
        }
        return new Blob([buf], { type: "audio/wav" });
      }

      function updatePip(prevText, orig, zh, isDraft) {
        if (!pipWin || pipWin.closed) return;
        const pp = pipWin.document.getElementById("pip-prev");
        const po = pipWin.document.getElementById("pip-orig");
        const pz = pipWin.document.getElementById("pip-zh");
        if (pp) pp.textContent = prevText || "";
        if (po) po.textContent = orig || "";
        if (pz) pz.textContent = (zh || orig || "") + (isDraft ? " ▌" : "");
      }

      function getOrCreateDraftCard(uid) {
        let el = document.getElementById(`utt-${uid}`);
        if (!el) {
          el = document.createElement("div");
          el.id = `utt-${uid}`;
          el.className = "item draft-card";
          el.innerHTML = `<div class="item-meta"><span class="m-left"></span><span class="m-right"></span></div><div class="item-orig"></div><div class="item-zh"></div>`;
          $("feed").appendChild(el);
        }
        return el;
      }

      function renderLiveUpdate(uid, orig, zh, lang, startSec, durSec, diagText, totalMs, isPartial, highConf) {
        const timeStr = fmtClock(startSec);
        $("latency-badge").textContent = `${totalMs} ms`;
        $("prev-line").textContent = prevFinalDisplay ? `上一句：${prevFinalDisplay}` : "";
        $("live-diag").textContent = diagText;

        const pill = $("live-pill");
        const zhEl = $("live-zh");
        $("live-orig").textContent = orig;
        if (isPartial) {
          pill.textContent = "● 即時修正中";
          pill.className = "pill draft";
          zhEl.className = "live-zh draft";
          zhEl.innerHTML = "";
          zhEl.appendChild(document.createTextNode(zh || orig));
          const cur = document.createElement("span");
          cur.className = "cursor";
          zhEl.appendChild(cur);
        } else {
          pill.textContent = "✓ 已定稿";
          pill.className = "pill";
          zhEl.className = "live-zh";
          zhEl.textContent = zh || orig;
        }
        updatePip(prevFinalDisplay, orig, zh, isPartial);

        const card = getOrCreateDraftCard(uid);
        card.className = isPartial ? "item draft-card" : "item";
        card.querySelector(".m-left").textContent = `[${timeStr}] ${lang || ""}${isPartial ? " · 即時修正中..." : ""}`;
        card.querySelector(".m-right").textContent = diagText;
        card.querySelector(".item-orig").textContent = orig;
        const cardZh = card.querySelector(".item-zh");
        if (zh && zh !== orig) {
          cardZh.textContent = zh;
          cardZh.classList.remove("hidden");
        } else {
          cardZh.textContent = "";
          cardZh.classList.add("hidden");
        }
        const feed = $("feed");
        feed.scrollTop = feed.scrollHeight;

        if (!isPartial) {
          records.push({ time: timeStr, startSec, endSec: startSec + durSec, original: orig, translation: zh, lang });
          prevFinalDisplay = zh || orig;
          // Only feed high-confidence non-crosstalk utterances into prevContext to avoid cascade poisoning
          if (highConf && !$("chk-multi").checked) {
            prevContext = (prevContext + " " + orig).slice(-240);
          } else if ($("chk-multi").checked) {
            prevContext = "";
          }
        }
      }

      function resetUtteranceBuffer() {
        pcmChunks = [];
        bufferedSamples = 0;
        lastPartialSentSamples = 0;
        silenceMs = 0;
        hasSpeech = false;
        lastDraftText = "";
        lastDraftZh = "";
        utteranceId++;
      }

      async function sendAudio(chunksSnapshot, samplesCount, uid, startSec, isPartial) {
        const durSec = samplesCount / TARGET_SR;
        if (durSec < 0.65) return;

        const isMulti = $("chk-multi").checked;
        const wavBlob = encodeWav16k(chunksSnapshot);
        const fd = new FormData();
        fd.append("audio", wavBlob, "chunk.wav");
        fd.append("source_lang", $("sel-lang").value);
        fd.append("target_zh", $("sel-zh").value);
        fd.append("translate", $("chk-translate").checked ? "true" : "false");
        fd.append("hotwords", $("inp-hotwords").value.trim());
        fd.append("prev_context", isMulti ? "" : prevContext.slice(-140));
        fd.append("is_partial", isPartial ? "true" : "false");
        fd.append("multi_speaker", isMulti ? "true" : "false");
        fd.append("last_text", lastDraftText);
        fd.append("last_translation", lastDraftZh);

        inFlight = true;
        $("vad-state").textContent = isPartial ? "即時修正字幕中..." : "正在定稿這一句...";
        const clientT0 = performance.now();
        const abortCtrl = new AbortController();
        const timeoutId = setTimeout(() => abortCtrl.abort(), isPartial ? 14000 : 22000);

        try {
          const res = await fetch("/api/transcribe_chunk", {
            method: "POST",
            body: fd,
            signal: abortCtrl.signal,
          });
          if (!res.ok) return;
          const data = await res.json();
          const totalMs = Math.round(performance.now() - clientT0);
          if (data.original) {
            const asrMs = data.asr_ms || 0;
            const llmMs = data.llm_ms || 0;
            const netMs = Math.max(0, totalMs - (data.latency_ms || (asrMs + llmMs)));
            const diagText = `語音 ${asrMs}ms · 翻譯 ${llmMs}ms · 網路 ${netMs}ms`;
            if (isPartial) {
              if (uid === utteranceId) {
                lastDraftText = data.original;
                lastDraftZh = data.translation || "";
                renderLiveUpdate(uid, data.original, data.translation || "", data.language || "", startSec, durSec, diagText, totalMs, true, Boolean(data.high_confidence));
              }
            } else {
              renderLiveUpdate(uid, data.original, data.translation || "", data.language || "", startSec, durSec, diagText, totalMs, false, Boolean(data.high_confidence));
            }
          } else if (!isPartial) {
            const emptyCard = document.getElementById(`utt-${uid}`);
            if (emptyCard && emptyCard.classList.contains("draft-card")) emptyCard.remove();
          }
        } catch (err) {
          if (err?.name === "AbortError") {
            $("vad-state").textContent = "逾時已跳過，繼續聆聽...";
          } else {
            console.error(err);
          }
        } finally {
          clearTimeout(timeoutId);
          inFlight = false;
          if (running) {
            maybeDispatchNow();
          }
        }
      }

      function maybeDispatchNow(forceFinal = false) {
        if (inFlight || !hasSpeech || !pcmChunks.length) {
          if (running && !inFlight && !hasSpeech) $("vad-state").textContent = "聆聽中...";
          return;
        }
        const bufferedSec = bufferedSamples / TARGET_SR;
        const isMulti = $("chk-multi").checked;
        const userMaxSec = parseFloat($("sel-chunk").value || "8.0");
        const maxUttSec = isMulti ? Math.min(userMaxSec, 5.0) : userMaxSec;
        const isStreaming = $("sel-mode").value === "streaming";

        // Adaptive silence threshold: cut quickly on micro-pauses during rapid multi-speaker handoffs
        let commitSilenceMs = 750;
        if (isMulti) {
          commitSilenceMs = bufferedSec >= 3.2 ? 350 : 550;
        } else if (bufferedSec >= 5.0) {
          commitSilenceMs = 500;
        }

        const shouldFinalize =
          forceFinal ||
          (silenceMs >= commitSilenceMs && bufferedSec >= 0.85) ||
          bufferedSec >= maxUttSec;

        if (shouldFinalize) {
          const snap = pcmChunks.slice();
          const cnt = bufferedSamples;
          const uid = utteranceId;
          const stSec = utteranceStartSec;
          resetUtteranceBuffer();
          sendAudio(snap, cnt, uid, stSec, false);
          return;
        }

        if (isStreaming) {
          const deltaSec = (bufferedSamples - lastPartialSentSamples) / TARGET_SR;
          if (bufferedSec >= 0.9 && deltaSec >= PARTIAL_STEP_SEC) {
            lastPartialSentSamples = bufferedSamples;
            const snap = pcmChunks.slice();
            sendAudio(snap, bufferedSamples, utteranceId, utteranceStartSec, true);
          }
        }
      }

      async function startCapture() {
        try {
          const dispStream = await navigator.mediaDevices.getDisplayMedia({
            video: { width: 1, height: 1, frameRate: 1 },
            audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
          });

          const audioTracks = dispStream.getAudioTracks();
          if (!audioTracks.length) {
            dispStream.getTracks().forEach((t) => t.stop());
            alert("沒有偵測到系統音訊！請在分享視窗選「整個螢幕」並務必勾選左下角「同時分享系統音訊」。");
            return;
          }
          dispStream.getVideoTracks().forEach((t) => t.stop());
          streams = [dispStream];

          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
          const mixDest = audioCtx.createGain();
          audioCtx.createMediaStreamSource(new MediaStream(audioTracks)).connect(mixDest);

          if ($("chk-mic").checked) {
            try {
              const micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
              streams.push(micStream);
              audioCtx.createMediaStreamSource(micStream).connect(mixDest);
            } catch (e) { console.warn("Mic skipped:", e); }
          }

          processor = audioCtx.createScriptProcessor(4096, 1, 1);
          const silentGain = audioCtx.createGain();
          silentGain.gain.value = 0;
          mixDest.connect(processor);
          processor.connect(silentGain);
          silentGain.connect(audioCtx.destination);

          running = true;
          startTimeMs = Date.now();
          resetUtteranceBuffer();

          $("btn-start").classList.add("hidden");
          $("btn-stop").classList.remove("hidden");
          $("status-dot").className = "dot live";
          $("status-sub").textContent = `即時滾動翻譯中・${hwSummary}`;
          $("vad-state").textContent = "聆聽中...";
          $("live-pill").textContent = "聆聽中";

          audioTracks[0].addEventListener("ended", stopCapture);

          processor.onaudioprocess = (ev) => {
            if (!running) return;
            const input = ev.inputBuffer.getChannelData(0);
            const down = downsampleBuffer(input, audioCtx.sampleRate, TARGET_SR);

            let sumSq = 0;
            for (let i = 0; i < down.length; i++) sumSq += down[i] * down[i];
            const rms = Math.sqrt(sumSq / down.length);
            $("meter-fill").style.width = `${Math.min(100, Math.round(rms * 650))}%`;

            const frameMs = (down.length / TARGET_SR) * 1000;
            const gate = parseFloat($("sel-gate").value || "0.015");

            if (rms > gate) {
              if (!hasSpeech) {
                utteranceStartSec = (Date.now() - startTimeMs) / 1000;
              }
              hasSpeech = true;
              silenceMs = 0;
              pcmChunks.push(down);
              bufferedSamples += down.length;
              if (!inFlight) $("vad-state").textContent = "收音中...";
            } else if (hasSpeech) {
              pcmChunks.push(down);
              bufferedSamples += down.length;
              silenceMs += frameMs;
            }

            while (bufferedSamples / TARGET_SR > MAX_BUFFER_SEC && pcmChunks.length > 1) {
              const dropped = pcmChunks.shift();
              bufferedSamples -= dropped.length;
            }

            maybeDispatchNow(false);
          };
        } catch (err) {
          alert("無法開始擷取音訊：" + (err.message || err));
        }
      }

      function stopCapture() {
        if (!running) return;
        maybeDispatchNow(true);
        running = false;
        try { processor?.disconnect(); } catch {}
        try { audioCtx?.close(); } catch {}
        streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
        streams = [];
        $("btn-start").classList.remove("hidden");
        $("btn-stop").classList.add("hidden");
        $("status-dot").className = "dot ok";
        $("status-sub").textContent = "已停止擷取（可點擊「產生會議重點」或匯出紀錄）";
        $("vad-state").textContent = "已停止";
        $("meter-fill").style.width = "0%";
      }

      async function openFloatingPiP() {
        const htmlContent = `
          <style>
            body { margin:0; padding:12px 16px; background:#0d0f12; color:#f8fafc; font-family:"Noto Sans TC","Segoe UI",sans-serif; display:flex; flex-direction:column; justify-content:center; gap:5px; min-height:100vh; box-sizing:border-box; }
            #pip-prev { font-size:12px; color:#64748b; line-height:1.35; border-bottom:1px dashed #1f242c; padding-bottom:4px; }
            #pip-orig { font-size:13px; color:#94a3b8; line-height:1.35; }
            #pip-zh { font-size:20px; font-weight:700; color:#5eead4; line-height:1.4; }
          </style>
          <div id="pip-prev">${prevFinalDisplay || ""}</div>
          <div id="pip-orig">${$("live-orig").textContent}</div>
          <div id="pip-zh">${$("live-zh").textContent}</div>
        `;
        try {
          if ("documentPictureInPicture" in window) {
            pipWin = await window.documentPictureInPicture.requestWindow({ width: 760, height: 175 });
            pipWin.document.body.innerHTML = htmlContent;
            return;
          }
        } catch (e) { console.warn(e); }
        pipWin = window.open("", "VoiceNoteLiveCaption", "popup,width=760,height=185");
        if (pipWin) {
          pipWin.document.title = "Teams 即時滾動字幕";
          pipWin.document.body.innerHTML = htmlContent;
        }
      }

      function downloadFile(content, filename, mime) {
        const blob = new Blob(["\uFEFF" + content], { type: mime + ";charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }

      $("btn-start").addEventListener("click", startCapture);
      $("btn-stop").addEventListener("click", stopCapture);
      $("btn-pip").addEventListener("click", openFloatingPiP);

      $("btn-clear").addEventListener("click", () => {
        records = [];
        prevContext = "";
        prevFinalDisplay = "";
        $("feed").innerHTML = "";
        $("summary-box").classList.add("hidden");
        $("summary-box").textContent = "";
        $("prev-line").textContent = "";
        $("live-orig").textContent = "已清空紀錄";
        $("live-zh").textContent = "";
      });

      $("btn-export-md").addEventListener("click", () => {
        if (!records.length) { alert("尚無定稿逐字稿紀錄"); return; }
        const parts = ["# Teams 即時會議紀錄\n"];
        if (!$("summary-box").classList.contains("hidden") && $("summary-box").textContent.trim()) {
          parts.push($("summary-box").textContent.trim(), "\n---\n");
        }
        parts.push("## 完整逐字稿\n");
        for (const r of records) {
          parts.push(`**[${r.time}]**\n${r.original}` + (r.translation && r.translation !== r.original ? `\n> ${r.translation}` : "") + "\n");
        }
        downloadFile(parts.join("\n"), `Teams_Live_${Date.now()}.md`, "text/markdown");
      });

      $("btn-export-srt").addEventListener("click", () => {
        if (!records.length) { alert("尚無定稿逐字稿紀錄"); return; }
        const lines = [];
        records.forEach((r, i) => {
          const body = r.translation && r.translation !== r.original ? `${r.original}\n${r.translation}` : r.original;
          lines.push(String(i + 1), `${fmtSrt(r.startSec)} --> ${fmtSrt(r.endSec)}`, body, "");
        });
        downloadFile(lines.join("\n"), `Teams_Live_${Date.now()}.srt`, "application/x-subrip");
      });

      $("btn-summary").addEventListener("click", async () => {
        if (!records.length) { alert("目前尚無定稿會議紀錄可整理"); return; }
        const btn = $("btn-summary");
        btn.disabled = true; btn.textContent = "整理會議重點中...";
        try {
          const res = await fetch("/api/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              lines: records,
              target_zh: $("sel-zh").value,
              hotwords: $("inp-hotwords").value.trim(),
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || "摘要失敗");
          $("summary-box").textContent = data.summary || "";
          $("summary-box").classList.remove("hidden");
        } catch (err) {
          alert("產生會議重點失敗：" + err.message);
        } finally {
          btn.disabled = false; btn.textContent = "📋 產生會議重點";
        }
      });
    })();
  </script>
</body>
</html>
"""

# -------------------- FastAPI Application --------------------

app = FastAPI(title="VoiceNote Studio Teams Live Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def index_page():
    return HTMLResponse(LIVE_HTML)


@app.get("/api/health")
def health():
    g = load_team_glossary(force_refresh=False)
    return {
        "status": "ok",
        "gpu_name": _runtime_diag["gpu_name"],
        "has_cuda": _runtime_diag["has_cuda"],
        "whisper_model": DEFAULT_WHISPER_MODEL,
        "whisper_device": _whisper_state["device"],
        "llm_model": DEFAULT_LLM_MODEL,
        "ollama_device": _runtime_diag["ollama_device"],
        "glossary_terms": len(g.get("terms", [])),
    }


def _glossary_payload(g: dict) -> dict:
    return {
        "summary": g.get("summary_text", ""),
        "terms_count": len(g.get("terms", [])),
        "replacements_count": len(g.get("replacements", [])),
        "notes_count": len(g.get("notes", [])),
        "terms_preview": g.get("terms", [])[:10],
        "source": g.get("loaded_from", ""),
        "loaded_at": g.get("loaded_at", ""),
        "edit_url": g.get("edit_url", GLOSSARY_EDIT_URL),
    }


@app.get("/api/glossary")
def get_glossary():
    return _glossary_payload(load_team_glossary(force_refresh=False))


@app.post("/api/reload_glossary")
def reload_glossary():
    return _glossary_payload(load_team_glossary(force_refresh=True))


@app.post("/api/transcribe_chunk")
async def transcribe_chunk(
    audio: UploadFile = File(...),
    source_lang: str = Form("auto"),
    target_zh: str = Form("zh-TW"),
    translate: str = Form("true"),
    hotwords: str = Form(""),
    prev_context: str = Form(""),
    is_partial: str = Form("false"),
    multi_speaker: str = Form("true"),
    last_text: str = Form(""),
    last_translation: str = Form(""),
):
    t0 = time.time()
    partial_mode = is_partial.lower() == "true"
    multi_mode = multi_speaker.lower() == "true"
    wav_bytes = await audio.read()
    if len(wav_bytes) < 2000:
        return {"original": "", "translation": "", "language": "", "is_partial": partial_mode, "high_confidence": False, "asr_ms": 0, "llm_ms": 0, "latency_ms": 0}

    try:
        audio_arr, _ = decode_wav_bytes_to_float32(wav_bytes)
    except Exception as exc:
        return JSONResponse({"error": f"音訊解碼失敗：{exc}"}, status_code=400)

    if audio_arr.size < 4000 or float(np.sqrt(np.mean(audio_arr ** 2))) < 0.004:
        return {"original": "", "translation": "", "language": "", "is_partial": partial_mode, "high_confidence": False, "asr_ms": 0, "llm_ms": 0, "latency_ms": 0}

    glossary = load_team_glossary(force_refresh=False)
    merged_hw_space, merged_hw_comma = merge_live_hotwords(hotwords, glossary.get("terms", []))

    lang_arg = None if source_lang in ("auto", "zh-en", "") else source_lang
    prompt_parts = []
    if merged_hw_comma:
        prompt_parts.append(f"Key terms: {merged_hw_comma}.")
    if prev_context and not multi_mode:
        prompt_parts.append(prev_context[-120:])
    init_prompt = " ".join(prompt_parts).strip() or None

    t_asr = time.time()
    with _gpu_lock:
        model, _ = get_live_whisper(DEFAULT_WHISPER_MODEL)
        kwargs = {
            "language": lang_arg,
            "vad_filter": not partial_mode,
            "initial_prompt": init_prompt,
            "beam_size": 1 if partial_mode else 3,
            "without_timestamps": partial_mode,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.2,
            "no_speech_threshold": 0.65,
        }
        if not partial_mode:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": 250 if multi_mode else 300}

        sig_params = inspect.signature(model.transcribe).parameters
        if merged_hw_space and "hotwords" in sig_params:
            kwargs["hotwords"] = merged_hw_space
        kwargs = {k: v for k, v in kwargs.items() if k in sig_params}

        try:
            segs, info = model.transcribe(audio_arr, **kwargs)
            detected_lang = getattr(info, "language", "") or ""
            text, high_conf = filter_reliable_segments(segs, multi_speaker=multi_mode)
        except Exception:
            model, _ = get_live_whisper(DEFAULT_WHISPER_MODEL, force_cpu=True)
            segs, info = model.transcribe(audio_arr, **kwargs)
            detected_lang = getattr(info, "language", "") or ""
            text, high_conf = filter_reliable_segments(segs, multi_speaker=multi_mode)
    asr_ms = int((time.time() - t_asr) * 1000)

    if not text:
        return {
            "original": "",
            "translation": "",
            "language": detected_lang,
            "is_partial": partial_mode,
            "high_confidence": False,
            "asr_ms": asr_ms,
            "llm_ms": 0,
            "latency_ms": int((time.time() - t0) * 1000),
        }

    if detected_lang.startswith("zh"):
        text = convert_zh(text, target_zh)
    if glossary.get("replacements"):
        text = apply_glossary_replacements(text, glossary["replacements"])

    translation = ""
    llm_ms = 0
    want_translate = translate.lower() == "true"
    if want_translate:
        if last_text and text.strip() == last_text.strip() and last_translation.strip():
            translation = last_translation.strip()
        else:
            en_words = re.findall(r"[A-Za-z]{2,}", text)
            if not detected_lang.startswith("zh") or len(en_words) >= 3:
                t_llm = time.time()
                rel_notes = select_relevant_glossary_notes(text, glossary.get("notes", []), is_partial=partial_mode)
                try:
                    translation = ollama_translate_line(
                        text,
                        target_zh,
                        DEFAULT_LLM_MODEL,
                        hotwords=merged_hw_comma,
                        prev_context=prev_context,
                        is_partial=partial_mode,
                        multi_speaker=multi_mode,
                        glossary_notes=rel_notes,
                    )
                except Exception:
                    translation = last_translation or ""
                llm_ms = int((time.time() - t_llm) * 1000)
            else:
                translation = text

    return {
        "original": text,
        "translation": translation,
        "language": detected_lang,
        "is_partial": partial_mode,
        "high_confidence": high_conf,
        "asr_ms": asr_ms,
        "llm_ms": llm_ms,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/api/summarize")
async def summarize_endpoint(payload: dict):
    lines = payload.get("lines") or []
    target_zh = payload.get("target_zh") or "zh-TW"
    hotwords = payload.get("hotwords") or ""
    if not lines:
        return JSONResponse({"error": "沒有可整理的逐字稿內容"}, status_code=400)
    glossary = load_team_glossary(force_refresh=False)
    _, merged_hw_comma = merge_live_hotwords(hotwords, glossary.get("terms", []))
    try:
        summary_md = ollama_summarize_live(
            lines,
            target_zh,
            DEFAULT_LLM_MODEL,
            hotwords=merged_hw_comma,
            glossary_notes=glossary.get("notes", []),
        )
        return {"summary": summary_md}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


def launch_with_cloudflare_tunnel(port: int = 8000):
    """Pre-warm Whisper + Ollama on GPU, sync team glossary, start Uvicorn and wait for Cloudflare DNS readiness."""
    print("📚 [0/2] 正在從 GitHub 自動同步團隊詞彙表 (glossary.txt)...")
    g = load_team_glossary(force_refresh=True)
    print(f"   ✅ 團隊詞庫：{g['summary_text']}（來源：{g['loaded_from']}）")

    print("🔥 [1/2] 正在預熱即時語音模型 (faster-whisper turbo) 到 GPU...")
    try:
        _, dev = get_live_whisper(DEFAULT_WHISPER_MODEL)
        print(f"   ✅ Whisper 就緒：{DEFAULT_WHISPER_MODEL} ({dev})")
    except Exception as e:
        print(f"   ⚠️ Whisper 預熱略過：{e}")

    print(f"🔥 [2/2] 正在預熱翻譯模型 ({DEFAULT_LLM_MODEL}) 到 GPU（消除冷啟動卡頓）...")
    ollama_dev = warm_up_ollama(DEFAULT_LLM_MODEL)
    print(f"   ✅ Ollama 狀態：{DEFAULT_LLM_MODEL} → {ollama_dev}")

    cf_bin = "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        print("🌐 正在下載免費 Cloudflare Quick Tunnel（免註冊、自動 HTTPS）...")
        subprocess.run(
            f"curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {cf_bin} && chmod +x {cf_bin}",
            shell=True,
            check=True,
        )

    server_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning"),
        daemon=True,
    )
    server_thread.start()
    time.sleep(2)

    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    public_url = None
    for line in iter(proc.stdout.readline, ""):
        m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            public_url = m.group(1)
            print("⏳ 正在等待 Cloudflare DNS 生效（約 3–8 秒，避免剛點開顯示找不到網站）...", flush=True)
            for _ in range(10):
                try:
                    r = requests.get(f"{public_url}/api/health", timeout=2)
                    if r.ok:
                        break
                except Exception:
                    time.sleep(1)

            print("\n" + "=" * 68)
            print("🎉 Teams 即時滾動翻譯伺服器已啟動！（多人防混亂＋團隊詞庫自動同步版）")
            print(f"   硬體診斷：{_runtime_diag['gpu_name']} ｜ Whisper: {_whisper_state['device']} ｜ Ollama: {_runtime_diag['ollama_device']}")
            print(f"   團隊詞庫：{g['summary_text']}")
            print(f"👉 零安裝瀏覽器字幕網址（用 Chrome / Edge 開啟）：\n   {public_url}")
            print("=" * 68 + "\n", flush=True)
            break

    if not public_url:
        raise RuntimeError("無法取得 Cloudflare Tunnel 公開網址，請重新執行此儲存格。")

    try:
        while proc.poll() is None:
            time.sleep(2)
    except KeyboardInterrupt:
        proc.terminate()
        print("已停止 Teams 即時翻譯伺服器。")


if __name__ == "__main__":
    launch_with_cloudflare_tunnel(8000)
