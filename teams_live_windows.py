"""
聲影筆記 — Windows Teams 原生置頂即時翻譯字幕小工具
直接透過 Windows WASAPI Loopback (PyAudioWPatch) 擷取 Teams 桌面版聲音（免裝虛擬音效卡），
將音訊即時傳送至您的免費 Google Colab T4 GPU 伺服器進行語音辨識與繁體中文翻譯。
"""

import io
import json
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import wave

import numpy as np
import requests

try:
    import pyaudiowpatch as pyaudio
except ImportError:
    pyaudio = None

TARGET_SR = 16000


def resample_to_16k_wav(pcm_bytes: bytes, in_rate: int, in_channels: int) -> tuple[bytes, float]:
    """Convert raw int16 PCM bytes from Windows WASAPI loopback to 16kHz mono WAV + RMS energy."""
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if in_channels > 1:
        arr = arr.reshape(-1, in_channels).mean(axis=1)
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0

    if in_rate != TARGET_SR and arr.size > 0:
        new_len = int(round(arr.size * TARGET_SR / in_rate))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr)

    int16_out = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(int16_out.tobytes())
    return buf.getvalue(), rms


class TeamsLiveOverlayApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("聲影筆記 — Teams 即時雙語翻譯字幕")
        self.root.geometry("820x290+180+620")
        self.root.configure(bg="#111317")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)

        self.running = False
        self.audio_queue: queue.Queue = queue.Queue(maxsize=12)
        self.records: list[dict] = []
        self.prev_context = ""
        self.start_ts = 0.0
        self.zh_font_size = 18
        self.controls_visible = True
        self.loopback_devices: list[dict] = []

        self._build_ui()
        self._refresh_devices()

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Top control frame (collapsible during meetings)
        self.ctrl_frame = tk.Frame(self.root, bg="#1a1d24", padx=10, pady=8)
        self.ctrl_frame.pack(fill="x")

        row1 = tk.Frame(self.ctrl_frame, bg="#1a1d24")
        row1.pack(fill="x", pady=(0, 6))

        tk.Label(row1, text="Colab 網址:", bg="#1a1d24", fg="#9ca3af", font=("Microsoft JhengHei UI", 9)).pack(side="left")
        self.url_var = tk.StringVar(value="")
        self.url_entry = tk.Entry(row1, textvariable=self.url_var, bg="#0e1014", fg="#f3f4f6", insertbackground="#5eead4", relief="flat", width=40)
        self.url_entry.pack(side="left", padx=(6, 10), fill="x", expand=True)

        self.btn_toggle = tk.Button(
            row1, text="▶ 開始即時翻譯", command=self.toggle_capture,
            bg="#14b8a6", fg="#042f2e", font=("Microsoft JhengHei UI", 9, "bold"),
            relief="flat", padx=12, pady=4, cursor="hand2"
        )
        self.btn_toggle.pack(side="left", padx=(0, 6))

        tk.Button(
            row1, text="收合設定", command=self.toggle_controls,
            bg="#2b303b", fg="#d1d5db", font=("Microsoft JhengHei UI", 9),
            relief="flat", padx=8, pady=4, cursor="hand2"
        ).pack(side="left")

        row2 = tk.Frame(self.ctrl_frame, bg="#1a1d24")
        row2.pack(fill="x")

        tk.Label(row2, text="音效輸出:", bg="#1a1d24", fg="#9ca3af", font=("Microsoft JhengHei UI", 9)).pack(side="left")
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(row2, textvariable=self.dev_var, state="readonly", width=26)
        self.dev_combo.pack(side="left", padx=(4, 10))

        tk.Label(row2, text="語言:", bg="#1a1d24", fg="#9ca3af", font=("Microsoft JhengHei UI", 9)).pack(side="left")
        self.lang_var = tk.StringVar(value="auto")
        ttk.Combobox(row2, textvariable=self.lang_var, values=["auto", "en", "ja", "ko", "zh"], state="readonly", width=7).pack(side="left", padx=(4, 10))

        tk.Label(row2, text="專有名詞:", bg="#1a1d24", fg="#9ca3af", font=("Microsoft JhengHei UI", 9)).pack(side="left")
        self.hw_var = tk.StringVar(value="")
        tk.Entry(row2, textvariable=self.hw_var, bg="#0e1014", fg="#f3f4f6", insertbackground="#5eead4", relief="flat", width=20).pack(side="left", padx=(4, 8), fill="x", expand=True)

        self.translate_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            row2, text="翻成繁中", variable=self.translate_var,
            bg="#1a1d24", fg="#e5e7eb", selectcolor="#0e1014", activebackground="#1a1d24",
            font=("Microsoft JhengHei UI", 9)
        ).pack(side="left")

        # Live Subtitle Display
        self.caption_frame = tk.Frame(self.root, bg="#111317", padx=16, pady=10)
        self.caption_frame.pack(fill="both", expand=True)

        self.orig_label = tk.Label(
            self.caption_frame,
            text="請先貼上 Colab 產生的 https://xxxx.trycloudflare.com 網址，再點「開始即時翻譯」",
            bg="#111317", fg="#94a3b8", font=("Segoe UI", 11),
            wraplength=780, justify="left", anchor="w"
        )
        self.orig_label.pack(fill="x", pady=(0, 6))

        self.zh_label = tk.Label(
            self.caption_frame,
            text="這裡會即時顯示 Teams 會議的繁體中文翻譯字幕",
            bg="#111317", fg="#5eead4", font=("Microsoft JhengHei UI", self.zh_font_size, "bold"),
            wraplength=780, justify="left", anchor="w"
        )
        self.zh_label.pack(fill="both", expand=True)

        # Bottom Status & Actions Bar
        bottom = tk.Frame(self.root, bg="#161920", padx=10, pady=5)
        bottom.pack(fill="x", side="bottom")

        self.status_var = tk.StringVar(value="待機中")
        tk.Label(bottom, textvariable=self.status_var, bg="#161920", fg="#9ca3af", font=("Microsoft JhengHei UI", 8.5)).pack(side="left")

        btn_cfg = dict(bg="#252a34", fg="#e5e7eb", font=("Microsoft JhengHei UI", 8.5), relief="flat", padx=7, pady=2, cursor="hand2")
        self.btn_expand = tk.Button(bottom, text="展開設定", command=self.toggle_controls, **btn_cfg)
        tk.Button(bottom, text="💾 匯出 .md", command=self.export_markdown, **btn_cfg).pack(side="right", padx=(4, 0))
        tk.Button(bottom, text="📋 會議重點", command=self.generate_summary, **btn_cfg).pack(side="right", padx=(4, 0))
        tk.Button(bottom, text="A+", command=lambda: self.adjust_font(2), **btn_cfg).pack(side="right", padx=(4, 0))
        tk.Button(bottom, text="A-", command=lambda: self.adjust_font(-2), **btn_cfg).pack(side="right", padx=(4, 0))

        self.root.bind("<Configure>", self._on_resize)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_resize(self, _event=None):
        w = max(320, self.root.winfo_width() - 36)
        self.orig_label.configure(wraplength=w)
        self.zh_label.configure(wraplength=w)

    def toggle_controls(self):
        if self.controls_visible:
            self.ctrl_frame.pack_forget()
            self.btn_expand.pack(side="right", padx=(4, 0))
            self.controls_visible = False
        else:
            self.btn_expand.pack_forget()
            self.ctrl_frame.pack(fill="x", before=self.caption_frame)
            self.controls_visible = True

    def adjust_font(self, delta: int):
        self.zh_font_size = max(12, min(32, self.zh_font_size + delta))
        self.zh_label.configure(font=("Microsoft JhengHei UI", self.zh_font_size, "bold"))

    def _refresh_devices(self):
        if pyaudio is None:
            self.status_var.set("⚠️ 尚未安裝 PyAudioWPatch，請執行 start_teams_live.bat 自動安裝")
            return
        try:
            with pyaudio.PyAudio() as p:
                default_lb = p.get_default_wasapi_loopback()
                devs = list(p.get_loopback_device_info_generator())
                self.loopback_devices = devs
                names = [f"[{d['index']}] {d['name']}" for d in devs]
                self.dev_combo["values"] = names
                if default_lb:
                    for i, d in enumerate(devs):
                        if d["index"] == default_lb["index"]:
                            self.dev_combo.current(i)
                            break
                elif names:
                    self.dev_combo.current(0)
        except Exception as exc:
            self.status_var.set(f"⚠️ 偵測 Windows 音效裝置失敗：{exc}")

    def toggle_capture(self):
        if self.running:
            self.stop_capture()
        else:
            self.start_capture()

    def start_capture(self):
        if pyaudio is None:
            messagebox.showerror("缺少套件", "請使用 start_teams_live.bat 啟動以自動安裝 PyAudioWPatch。")
            return
        server_url = self.url_var.get().strip().rstrip("/")
        if not server_url.startswith("http"):
            messagebox.showwarning("請輸入網址", "請先貼上 Colab 產生的 https://xxxx.trycloudflare.com 網址！")
            return
        if not self.loopback_devices:
            messagebox.showerror("找不到音效裝置", "偵測不到 Windows WASAPI Loopback 輸出裝置。")
            return

        self.running = True
        self.start_ts = time.time()
        self.btn_toggle.configure(text="⏹ 停止翻譯", bg="#ef4444", fg="#ffffff")
        self.status_var.set("正在連線並聆聽 Teams 聲音...")

        dev = self.loopback_devices[max(0, self.dev_combo.current())]
        threading.Thread(target=self._capture_loop, args=(dev,), daemon=True).start()
        threading.Thread(target=self._worker_loop, args=(server_url,), daemon=True).start()

    def stop_capture(self):
        self.running = False
        self.btn_toggle.configure(text="▶ 開始即時翻譯", bg="#14b8a6", fg="#042f2e")
        self.status_var.set("已停止即時翻譯")

    def _capture_loop(self, dev: dict):
        in_rate = int(dev["defaultSampleRate"])
        in_ch = int(dev["maxInputChannels"])
        frames_per_buf = max(512, int(in_rate * 0.1))  # 100 ms frames

        buf_frames = []
        has_speech = False
        silence_sec = 0.0
        buffered_sec = 0.0

        try:
            with pyaudio.PyAudio() as p:
                with p.open(
                    format=pyaudio.paInt16,
                    channels=in_ch,
                    rate=in_rate,
                    input=True,
                    input_device_index=dev["index"],
                    frames_per_buffer=frames_per_buf,
                ) as stream:
                    while self.running:
                        raw = stream.read(frames_per_buf, exception_on_overflow=False)
                        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0

                        if rms > 0.008:
                            has_speech = True
                            silence_sec = 0.0
                            buf_frames.append(raw)
                            buffered_sec += 0.1
                        elif has_speech:
                            buf_frames.append(raw)
                            buffered_sec += 0.1
                            silence_sec += 0.1

                        if has_speech and ((silence_sec >= 0.65 and buffered_sec >= 1.2) or buffered_sec >= 4.8):
                            pcm_bytes = b"".join(buf_frames)
                            wav_bytes, _ = resample_to_16k_wav(pcm_bytes, in_rate, in_ch)
                            ts_label = time.strftime("%H:%M:%S")
                            try:
                                self.audio_queue.put_nowait((wav_bytes, ts_label))
                            except queue.Full:
                                pass
                            buf_frames = []
                            has_speech = False
                            silence_sec = 0.0
                            buffered_sec = 0.0
        except Exception as exc:
            self.root.after(0, lambda: self.status_var.set(f"❌ 錄音錯誤：{exc}"))
            self.root.after(0, self.stop_capture)

    def _worker_loop(self, server_url: str):
        endpoint = f"{server_url}/api/transcribe_chunk"
        while self.running or not self.audio_queue.empty():
            try:
                wav_bytes, ts_label = self.audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                resp = requests.post(
                    endpoint,
                    files={"audio": ("chunk.wav", wav_bytes, "audio/wav")},
                    data={
                        "source_lang": self.lang_var.get(),
                        "target_zh": "zh-TW",
                        "translate": "true" if self.translate_var.get() else "false",
                        "hotwords": self.hw_var.get().strip(),
                        "prev_context": self.prev_context[-140:],
                    },
                    timeout=30,
                )
                if resp.ok:
                    data = resp.json()
                    orig = (data.get("original") or "").strip()
                    zh = (data.get("translation") or "").strip()
                    lat = data.get("latency_ms", 0)
                    if orig:
                        self.prev_context = (self.prev_context + " " + orig)[-240:]
                        self.records.append({"time": ts_label, "original": orig, "translation": zh})
                        self.root.after(0, lambda o=orig, z=zh, l=lat: self._update_caption(o, z, l))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self.status_var.set(f"⚠️ 連線暫時失敗：{e}"))

    def _update_caption(self, orig: str, zh: str, latency_ms: int):
        self.orig_label.configure(text=orig)
        self.zh_label.configure(text=zh or orig)
        self.status_var.set(f"即時翻譯中・延遲 {latency_ms} ms・累計 {len(self.records)} 句")

    def generate_summary(self):
        if not self.records:
            messagebox.showinfo("尚無內容", "目前還沒有會議紀錄可以整理。")
            return
        server_url = self.url_var.get().strip().rstrip("/")
        if not server_url.startswith("http"):
            messagebox.showwarning("請輸入網址", "請先輸入 Colab 伺服器網址。")
            return
        self.status_var.set("正在請 Colab AI 整理會議重點...")

        def _task():
            try:
                resp = requests.post(
                    f"{server_url}/api/summarize",
                    json={"lines": self.records, "target_zh": "zh-TW", "hotwords": self.hw_var.get().strip()},
                    timeout=180,
                )
                data = resp.json()
                if not resp.ok:
                    raise RuntimeError(data.get("error") or "摘要失敗")
                summary = data.get("summary", "")
                self.root.after(0, lambda: self._show_summary_window(summary))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("摘要失敗", str(exc)))
            finally:
                self.root.after(0, lambda: self.status_var.set("會議重點整理完成"))

        threading.Thread(target=_task, daemon=True).start()

    def _show_summary_window(self, summary_md: str):
        win = tk.Toplevel(self.root)
        win.title("Teams 會議重點整理")
        win.geometry("680x520")
        txt = tk.Text(win, wrap="word", font=("Microsoft JhengHei UI", 10.5), bg="#14161a", fg="#f3f4f6", padx=14, pady=12)
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", summary_md)

    def export_markdown(self):
        if not self.records:
            messagebox.showinfo("尚無內容", "目前尚無逐字稿可匯出。")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".md",
            initialfile=f"Teams_Live_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")],
        )
        if not path:
            return
        lines = ["# Teams 即時會議逐字稿\n"]
        for r in self.records:
            lines.append(f"**[{r['time']}]**\n{r['original']}")
            if r.get("translation") and r["translation"] != r["original"]:
                lines.append(f"> {r['translation']}")
            lines.append("")
        Path(path).write_text("\n".join(lines), encoding="utf-8-sig")
        messagebox.showinfo("匯出成功", f"已儲存至：\n{path}")

    def _on_close(self):
        self.running = False
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    TeamsLiveOverlayApp(root)
    root.mainloop()
