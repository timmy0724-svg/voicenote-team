"""
聲影筆記 Teams 即時翻譯伺服器 — Google Colab 免費 GPU 版（$0 API 費用）
結合 faster-whisper (turbo, 常駐 GPU) + Ollama (Qwen2.5, 常駐 GPU) + FastAPI + Cloudflare Quick Tunnel
同時支援：
  1. 零安裝瀏覽器即時字幕頁（Chrome / Edge 直接擷取 Windows 系統音訊，含浮動置頂子母字幕視窗）
  2. Windows 原生 WASAPI Loopback 置頂字幕小工具（teams_live_windows.py）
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
import tempfile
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

cc_s2twp = OpenCC("s2twp")
cc_tw2s = OpenCC("tw2s")

_gpu_lock = threading.Lock()
_whisper_state = {"model": None, "name": None, "device": None}
_cuda_preloaded = False

# Common Whisper hallucination phrases on quiet / noisy segments
HALLUCINATION_PATTERNS = [
    r"^(thank you\.?|thanks for watching\.?|bye\.?|you\.?)$",
    r"^(請不吝點讚|感謝觀看|謝謝收看|字幕由|訂閱頻道|謝謝大家觀看|支持明鏡|amara\.org)",
    r"^[\s\.,!\?。，！？…~\-]+$",
]


def preload_nvidia_cuda_libs():
    global _cuda_preloaded
    if _cuda_preloaded:
        return
    _cuda_preloaded = True
    try:
        roots = list(site.getsitepackages()) + ["/usr/local/lib", "/usr/lib/x86_64-linux-gnu"]
        lib_dirs = []
        for r in roots:
            for sub in ("nvidia/cudnn/lib", "nvidia/cublas/lib", "nvidia/cuda_runtime/lib"):
                d = os.path.join(r, sub)
                if os.path.isdir(d):
                    lib_dirs.append(d)
        if lib_dirs:
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur] if cur else []))
            for d in lib_dirs:
                for pat in ("libcudnn_ops.so*", "libcudnn_cnn.so*", "libcudnn.so*", "libcublas.so*", "libcublasLt.so*"):
                    for so_path in sorted(glob.glob(os.path.join(d, pat))):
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


def get_live_whisper(model_name: str = DEFAULT_WHISPER_MODEL):
    """Keep Whisper warm in GPU VRAM for sub-second live caption latency."""
    import torch
    from faster_whisper import WhisperModel

    preload_nvidia_cuda_libs()
    if _whisper_state["model"] is not None and _whisper_state["name"] == model_name:
        return _whisper_state["model"], _whisper_state["device"]

    attempts = []
    if torch.cuda.is_available():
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


def ollama_translate_line(text: str, target_zh: str, llm_model: str, hotwords: str = "", prev_context: str = "") -> str:
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"
    ctx_note = f"前文參考：{prev_context[-120:]}\n" if prev_context else ""
    hw_note = f"專有名詞請保留英文：{hotwords}\n" if hotwords else ""
    prompt = (
        f"{hw_note}{ctx_note}"
        f"請把下面這句即時會議發言自然精準地翻成「{zh_label}」。\n"
        f"規則：只輸出翻譯結果本身，不要加引號、解釋或前綴；公司名、產品名與常見英文縮寫（如 Via, SI, API, OKR）保留英文。\n"
        f"原文：{text}"
    )
    payload = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": f"你是低延遲同步口譯員，只輸出精準流暢的{zh_label}，絕不輸出多餘說明。"},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 256},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=30)
    if not resp.ok:
        return ""
    out = resp.json().get("message", {}).get("content", "").strip()
    out = re.sub(r"^(翻譯|譯文|中文)[:：]\s*", "", out).strip()
    return convert_zh(out, target_zh)


def ollama_summarize_live(lines: list[dict], target_zh: str, llm_model: str, hotwords: str = "") -> str:
    zh_label = "簡體中文" if target_zh == "zh-CN" else "繁體中文（台灣慣用語）"
    formatted = "\n".join(
        f"[{item.get('time', '')}] {item.get('original', '')}"
        + (f" （譯：{item.get('translation', '')}）" if item.get("translation") and item.get("translation") != item.get("original") else "")
        for item in lines
    )
    if len(formatted) > 14000:
        formatted = formatted[-14000:]
    hw_note = f"專有名詞參考：{hotwords}\n" if hotwords else ""
    prompt = (
        f"{hw_note}請根據以下 Teams 即時會議紀錄，以「{zh_label}」整理成 Markdown 會議重點，固定包含這 4 個區塊：\n"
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
  <title>聲影筆記 — Teams 即時雙語翻譯字幕</title>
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
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--muted); }
    .dot.live { background: var(--danger); box-shadow: 0 0 10px var(--danger); animation: pulse 1.2s infinite; }
    .dot.ok { background: var(--success); }
    @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.35; } }
    h1 { margin: 0; font-size: 16px; font-weight: 700; }
    .sub { font-size: 12px; color: var(--muted); }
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
      display: grid; grid-template-columns: 330px minmax(0, 1fr); gap: 18px;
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
    .card-b { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
    label.field { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
    select, input[type="text"] {
      width: 100%; padding: 8px 10px; border-radius: 7px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 13px;
    }
    .row-chk { display: flex; align-items: center; gap: 8px; font-size: 13px; cursor: pointer; }
    .meter-wrap { height: 8px; border-radius: 99px; background: var(--bg); overflow: hidden; }
    .meter-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.08s linear; }
    .tip-box {
      padding: 10px 12px; border-radius: 8px; background: rgba(20,184,166,0.1);
      border: 1px solid rgba(20,184,166,0.3); font-size: 12px; color: #ccfbf1; line-height: 1.55;
    }
    .live-banner {
      padding: 16px 20px; background: #0b0c0e; border-bottom: 1px solid var(--border);
      min-height: 112px; display: flex; flex-direction: column; justify-content: center; gap: 6px;
    }
    .live-orig { font-size: 15px; color: #cbd5e1; }
    .live-zh { font-size: 22px; font-weight: 700; color: #5eead4; line-height: 1.4; }
    .feed {
      padding: 14px 18px; max-height: 540px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 10px;
    }
    .item {
      padding: 10px 13px; border-radius: 9px; background: var(--subtle);
      border: 1px solid var(--border);
    }
    .item-meta { font-size: 11.5px; color: var(--muted); font-family: monospace; margin-bottom: 4px; display: flex; justify-content: space-between; }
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
  <header>
    <div class="brand">
      <span id="status-dot" class="dot ok"></span>
      <div>
        <h1>聲影筆記 — Teams 即時翻譯字幕（免費 GPU 版）</h1>
        <div id="status-sub" class="sub">Colab T4 GPU 就緒・支援 Windows Teams 桌面版系統音訊即時擷取</div>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button id="btn-pip" class="btn" type="button" title="彈出可置頂在 Teams 畫面上的浮動字幕視窗">📌 彈出置頂浮動字幕</button>
      <button id="btn-summary" class="btn" type="button">📋 產生會議重點</button>
      <button id="btn-export-md" class="btn" type="button">匯出 .md</button>
      <button id="btn-export-srt" class="btn" type="button">匯出 .srt</button>
      <button id="btn-clear" class="btn" type="button">清空</button>
    </div>
  </header>

  <main class="wrap">
    <aside class="card">
      <div class="card-h">
        <span>音訊擷取與翻譯設定</span>
        <span id="latency-badge" class="sub">-- ms</span>
      </div>
      <div class="card-b">
        <div class="tip-box">
          <strong>Windows 擷取 Teams 桌面版聲音步驟：</strong><br>
          1. 點下方「開始擷取 Teams 聲音」<br>
          2. 在跳出視窗選 <strong>「整個螢幕 (Entire Screen)」</strong><br>
          3. <strong>務必勾選左下角「同時分享系統音訊」</strong> → 按分享<br>
          （本頁會立刻停用畫面、只收聲音，絕不錄製螢幕！）
        </div>

        <button id="btn-start" class="btn btn-primary" type="button" style="justify-content:center; padding:11px;">
          🎧 開始擷取 Teams 聲音（即時翻譯）
        </button>
        <button id="btn-stop" class="btn btn-danger hidden" type="button" style="justify-content:center; padding:11px;">
          ⏹ 停止即時翻譯
        </button>

        <div>
          <div style="display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:4px;">
            <span>即時音量偵測</span>
            <span id="vad-state">待機中</span>
          </div>
          <div class="meter-wrap"><div id="meter-fill" class="meter-fill"></div></div>
        </div>

        <label class="row-chk">
          <input id="chk-mic" type="checkbox" />
          <span>同時收錄我的麥克風（雙向都翻）</span>
        </label>

        <label class="field">
          對方主要語言
          <select id="sel-lang">
            <option value="auto" selected>自動偵測（推薦・中英日韓皆可）</option>
            <option value="en">英文（English → 繁中）</option>
            <option value="ja">日文（日本語 → 繁中）</option>
            <option value="ko">韓文（한국어 → 繁中）</option>
            <option value="zh">中英夾雜（保留原字）</option>
          </select>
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
          專有名詞／英文詞彙提示（防止音譯錯字）
          <input id="inp-hotwords" type="text" placeholder="例：Via, SI, API, OKR, Teams" />
        </label>

        <label class="field">
          斷句速度（越小越快出字，越大句意越完整）
          <select id="sel-chunk">
            <option value="3.5">極速模式（約 2–3.5 秒）</option>
            <option value="5.0" selected>平衡模式（約 2.5–5 秒・推薦）</option>
            <option value="7.0">完整語意模式（約 4–7 秒）</option>
          </select>
        </label>
      </div>
    </aside>

    <section class="card">
      <div class="live-banner">
        <div id="live-orig" class="live-orig">等待開始擷取 Teams 會議聲音...</div>
        <div id="live-zh" class="live-zh">點擊左側按鈕後，這裡與置頂浮動視窗會即時顯示繁體中文翻譯</div>
      </div>

      <div id="feed" class="feed"></div>
      <div id="summary-box" class="summary-box hidden"></div>
    </section>
  </main>

  <script>
    (() => {
      const TARGET_SR = 16000;
      let running = false;
      let audioCtx = null;
      let streams = [];
      let processor = null;
      let pcmChunks = [];
      let speechSamples = 0;
      let silenceMs = 0;
      let hasSpeech = false;
      let inFlight = 0;
      let prevContext = "";
      let startTimeMs = 0;
      let records = [];
      let pipWin = null;

      const $ = (id) => document.getElementById(id);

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

      function updatePip(orig, zh) {
        if (!pipWin || pipWin.closed) return;
        const po = pipWin.document.getElementById("pip-orig");
        const pz = pipWin.document.getElementById("pip-zh");
        if (po) po.textContent = orig || "";
        if (pz) pz.textContent = zh || orig || "";
      }

      function appendRecord(orig, zh, lang, elapsedSec, durationSec, latencyMs) {
        const timeStr = fmtClock(elapsedSec);
        const rec = { time: timeStr, startSec: elapsedSec, endSec: elapsedSec + durationSec, original: orig, translation: zh, lang };
        records.push(rec);
        $("live-orig").textContent = orig;
        $("live-zh").textContent = zh || orig;
        $("latency-badge").textContent = `${latencyMs} ms`;
        updatePip(orig, zh);

        const div = document.createElement("div");
        div.className = "item";
        div.innerHTML = `
          <div class="item-meta"><span>[${timeStr}] ${lang || ""}</span><span>${latencyMs} ms</span></div>
          <div class="item-orig"></div>
          ${zh && zh !== orig ? `<div class="item-zh"></div>` : ""}
        `;
        div.querySelector(".item-orig").textContent = orig;
        if (zh && zh !== orig) div.querySelector(".item-zh").textContent = zh;
        const feed = $("feed");
        feed.appendChild(div);
        feed.scrollTop = feed.scrollHeight;
      }

      async function sendChunk(chunksCopy, chunkStartSec, durationSec) {
        const wavBlob = encodeWav16k(chunksCopy);
        const fd = new FormData();
        fd.append("audio", wavBlob, "chunk.wav");
        fd.append("source_lang", $("sel-lang").value);
        fd.append("target_zh", $("sel-zh").value);
        fd.append("translate", $("chk-translate").checked ? "true" : "false");
        fd.append("hotwords", $("inp-hotwords").value.trim());
        fd.append("prev_context", prevContext.slice(-150));

        inFlight++;
        $("vad-state").textContent = `翻譯運算中（排隊 ${inFlight}）...`;
        try {
          const res = await fetch("/api/transcribe_chunk", { method: "POST", body: fd });
          if (!res.ok) return;
          const data = await res.json();
          if (data.original) {
            prevContext = (prevContext + " " + data.original).slice(-240);
            appendRecord(data.original, data.translation || "", data.language || "", chunkStartSec, durationSec, data.latency_ms || 0);
          }
        } catch (err) {
          console.error(err);
        } finally {
          inFlight = Math.max(0, inFlight - 1);
          if (running && inFlight === 0) $("vad-state").textContent = "聆聽中...";
        }
      }

      function flushBuffer() {
        if (!pcmChunks.length || !hasSpeech) {
          pcmChunks = [];
          speechSamples = 0;
          silenceMs = 0;
          hasSpeech = false;
          return;
        }
        const totalSamples = pcmChunks.reduce((a, b) => a + b.length, 0);
        const durSec = totalSamples / TARGET_SR;
        if (durSec < 0.7) return;
        const copy = pcmChunks;
        const chunkEndSec = (Date.now() - startTimeMs) / 1000;
        const chunkStartSec = Math.max(0, chunkEndSec - durSec);
        pcmChunks = [];
        speechSamples = 0;
        silenceMs = 0;
        hasSpeech = false;
        sendChunk(copy, chunkStartSec, durSec);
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
          // Stop video track immediately so zero screen video is captured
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
            } catch (e) {
              console.warn("Mic capture skipped:", e);
            }
          }

          processor = audioCtx.createScriptProcessor(4096, 1, 1);
          const silentGain = audioCtx.createGain();
          silentGain.gain.value = 0;
          mixDest.connect(processor);
          processor.connect(silentGain);
          silentGain.connect(audioCtx.destination);

          running = true;
          startTimeMs = Date.now();
          pcmChunks = [];
          speechSamples = 0;
          silenceMs = 0;
          hasSpeech = false;

          $("btn-start").classList.add("hidden");
          $("btn-stop").classList.remove("hidden");
          $("status-dot").className = "dot live";
          $("status-sub").textContent = "即時擷取 Teams 聲音與翻譯中...";
          $("vad-state").textContent = "聆聽中...";

          audioTracks[0].addEventListener("ended", stopCapture);

          processor.onaudioprocess = (ev) => {
            if (!running) return;
            const input = ev.inputBuffer.getChannelData(0);
            const down = downsampleBuffer(input, audioCtx.sampleRate, TARGET_SR);

            let sumSq = 0;
            for (let i = 0; i < down.length; i++) sumSq += down[i] * down[i];
            const rms = Math.sqrt(sumSq / down.length);
            const pct = Math.min(100, Math.round(rms * 650));
            $("meter-fill").style.width = `${pct}%`;

            const frameMs = (down.length / TARGET_SR) * 1000;
            const maxChunkSec = parseFloat($("sel-chunk").value || "5.0");

            if (rms > 0.008) {
              hasSpeech = true;
              silenceMs = 0;
              pcmChunks.push(down);
              speechSamples += down.length;
              if (inFlight === 0) $("vad-state").textContent = "偵測到人聲...";
            } else if (hasSpeech) {
              pcmChunks.push(down);
              silenceMs += frameMs;
              const bufferedSec = pcmChunks.reduce((a, b) => a + b.length, 0) / TARGET_SR;
              if (silenceMs >= 650 && bufferedSec >= 1.3) {
                flushBuffer();
              }
            }

            const totalBufferedSec = pcmChunks.reduce((a, b) => a + b.length, 0) / TARGET_SR;
            if (hasSpeech && totalBufferedSec >= maxChunkSec) {
              flushBuffer();
            }
          };
        } catch (err) {
          alert("無法開始擷取音訊：" + (err.message || err));
        }
      }

      function stopCapture() {
        if (!running) return;
        flushBuffer();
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
            body { margin:0; padding:12px 16px; background:#0d0f12; color:#f8fafc; font-family:"Noto Sans TC","Segoe UI",sans-serif; display:flex; flex-direction:column; justify-content:center; min-height:100vh; box-sizing:border-box; }
            #pip-orig { font-size:13px; color:#94a3b8; margin-bottom:4px; line-height:1.4; }
            #pip-zh { font-size:20px; font-weight:700; color:#5eead4; line-height:1.45; }
          </style>
          <div id="pip-orig">${$("live-orig").textContent}</div>
          <div id="pip-zh">${$("live-zh").textContent}</div>
        `;
        try {
          if ("documentPictureInPicture" in window) {
            pipWin = await window.documentPictureInPicture.requestWindow({ width: 720, height: 150 });
            pipWin.document.body.innerHTML = htmlContent;
            return;
          }
        } catch (e) { console.warn(e); }
        pipWin = window.open("", "VoiceNoteLiveCaption", "popup,width=720,height=160");
        if (pipWin) {
          pipWin.document.title = "Teams 即時字幕";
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
        $("feed").innerHTML = "";
        $("summary-box").classList.add("hidden");
        $("summary-box").textContent = "";
        $("live-orig").textContent = "已清空紀錄";
        $("live-zh").textContent = "";
      });

      $("btn-export-md").addEventListener("click", () => {
        if (!records.length) { alert("尚無逐字稿紀錄"); return; }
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
        if (!records.length) { alert("尚無逐字稿紀錄"); return; }
        const lines = [];
        records.forEach((r, i) => {
          const body = r.translation && r.translation !== r.original ? `${r.original}\n${r.translation}` : r.original;
          lines.push(String(i + 1), `${fmtSrt(r.startSec)} --> ${fmtSrt(r.endSec)}`, body, "");
        });
        downloadFile(lines.join("\n"), `Teams_Live_${Date.now()}.srt`, "application/x-subrip");
      });

      $("btn-summary").addEventListener("click", async () => {
        if (!records.length) { alert("目前尚無會議紀錄可整理"); return; }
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
    return {"status": "ok", "whisper": DEFAULT_WHISPER_MODEL, "llm": DEFAULT_LLM_MODEL}


@app.post("/api/transcribe_chunk")
async def transcribe_chunk(
    audio: UploadFile = File(...),
    source_lang: str = Form("auto"),
    target_zh: str = Form("zh-TW"),
    translate: str = Form("true"),
    hotwords: str = Form(""),
    prev_context: str = Form(""),
):
    t0 = time.time()
    wav_bytes = await audio.read()
    if len(wav_bytes) < 2000:
        return {"original": "", "translation": "", "language": "", "latency_ms": 0}

    try:
        audio_arr, _ = decode_wav_bytes_to_float32(wav_bytes)
    except Exception as exc:
        return JSONResponse({"error": f"音訊解碼失敗：{exc}"}, status_code=400)

    if audio_arr.size < 4000 or float(np.sqrt(np.mean(audio_arr ** 2))) < 0.004:
        return {"original": "", "translation": "", "language": "", "latency_ms": 0}

    lang_arg = None if source_lang in ("auto", "zh-en", "") else source_lang
    prompt_parts = []
    if hotwords:
        prompt_parts.append(f"Key terms: {hotwords}.")
    if prev_context:
        prompt_parts.append(prev_context[-120:])
    init_prompt = " ".join(prompt_parts).strip() or None

    with _gpu_lock:
        model, _ = get_live_whisper(DEFAULT_WHISPER_MODEL)
        kwargs = {
            "language": lang_arg,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 300},
            "initial_prompt": init_prompt,
            "beam_size": 3,
            "condition_on_previous_text": False,
        }
        if hotwords and "hotwords" in inspect.signature(model.transcribe).parameters:
            kwargs["hotwords"] = hotwords

        segs, info = model.transcribe(audio_arr, **kwargs)
        detected_lang = getattr(info, "language", "") or ""
        text = " ".join((s.text or "").strip() for s in segs if (s.text or "").strip()).strip()

    if is_hallucination(text):
        return {"original": "", "translation": "", "language": detected_lang, "latency_ms": int((time.time() - t0) * 1000)}

    if detected_lang.startswith("zh"):
        text = convert_zh(text, target_zh)

    translation = ""
    want_translate = translate.lower() == "true"
    if want_translate:
        # Only call LLM if non-Chinese or contains substantial English
        en_words = re.findall(r"[A-Za-z]{2,}", text)
        if not detected_lang.startswith("zh") or len(en_words) >= 3:
            try:
                translation = ollama_translate_line(text, target_zh, DEFAULT_LLM_MODEL, hotwords=hotwords, prev_context=prev_context)
            except Exception:
                translation = ""
        else:
            translation = text

    return {
        "original": text,
        "translation": translation,
        "language": detected_lang,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/api/summarize")
async def summarize_endpoint(payload: dict):
    lines = payload.get("lines") or []
    target_zh = payload.get("target_zh") or "zh-TW"
    hotwords = payload.get("hotwords") or ""
    if not lines:
        return JSONResponse({"error": "沒有可整理的逐字稿內容"}, status_code=400)
    try:
        summary_md = ollama_summarize_live(lines, target_zh, DEFAULT_LLM_MODEL, hotwords=hotwords)
        return {"summary": summary_md}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


def launch_with_cloudflare_tunnel(port: int = 8000):
    """Pre-warm Whisper + Ollama on GPU, start Uvicorn and Cloudflare Quick Tunnel."""
    print("🔥 正在預熱即時語音模型 (faster-whisper turbo) 到 GPU，確保字幕 1–2 秒內出字...")
    try:
        _, dev = get_live_whisper(DEFAULT_WHISPER_MODEL)
        print(f"   ✅ Whisper 即時模型就緒：{DEFAULT_WHISPER_MODEL} ({dev})")
    except Exception as e:
        print(f"   ⚠️ Whisper 預熱略過（將於首次收到音訊時載入）：{e}")

    # Install cloudflared if missing
    cf_bin = "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        print("🌐 正在下載免費 Cloudflare Quick Tunnel（免註冊、自動 HTTPS）...")
        subprocess.run(
            f"curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {cf_bin} && chmod +x {cf_bin}",
            shell=True,
            check=True,
        )

    # Start Uvicorn in background thread
    server_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning"),
        daemon=True,
    )
    server_thread.start()
    time.sleep(2)

    # Start Cloudflare Quick Tunnel and extract public HTTPS URL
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
            print("\n" + "=" * 68)
            print("🎉 Teams 即時翻譯伺服器已啟動！（100% 免費・零 API 費用）")
            print(f"👉 零安裝瀏覽器字幕網址（用 Chrome / Edge 開啟）：\n   {public_url}")
            print("👉 若使用 Windows 桌面置頂小工具，請將上面網址貼入工具中即可！")
            print("=" * 68 + "\n", flush=True)
            break

    if not public_url:
        raise RuntimeError("無法取得 Cloudflare Tunnel 公開網址，請重新執行此儲存格。")

    # Keep Colab cell alive until user clicks Stop
    try:
        while proc.poll() is None:
            time.sleep(2)
    except KeyboardInterrupt:
        proc.terminate()
        print("已停止 Teams 即時翻譯伺服器。")


if __name__ == "__main__":
    launch_with_cloudflare_tunnel(8000)
