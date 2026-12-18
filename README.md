# 🎙️ 聲影筆記 VoiceNote Studio（團隊免費 AI 會議工具箱）

**100% 免費（零 API 費用）・免裝重型軟體・不存大家的錄音檔或會議紀錄**

每位團隊成員點選下方按鈕後，都會使用**自己獨立的 Google Colab 免費 T4 GPU** 執行，互不干擾，關掉分頁即自動清除所有暫存音檔。

---

## 🚀 一鍵開啟 Google Colab（點藍色按鈕直接使用）

### 🌟 推薦：二合一全功能版（錄音錄影逐字稿 ＋ Teams 即時翻譯）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmy0724-svg/voicenote-team/blob/main/VoiceNote_Studio_Team_AllInOne.ipynb)

- **一鍵網址（可直接貼到公司群組）**：  
  `https://colab.research.google.com/github/timmy0724-svg/voicenote-team/blob/main/VoiceNote_Studio_Team_AllInOne.ipynb`

---

### 或單獨開啟個別工具

| 工具 | 適用情境 | 一鍵開啟 |
| :--- | :--- | :--- |
| **📝 錄音／錄影轉逐字稿 & 會議重點** | 會議錄影／錄音檔轉中英夾雜逐字稿、AI 修正諧音誤聽、講者改名、會議摘要與待辦清單、匯出 `.md` / `.txt` / `.srt` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmy0724-svg/voicenote-team/blob/main/VoiceNote_Studio_Colab_Free.ipynb) |
| **🎧 Teams 會議即時雙語翻譯字幕** | 開 Microsoft Teams 時即時擷取聲音、彈出置頂繁體中文浮動字幕、會後一鍵整理會議重點 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmy0724-svg/voicenote-team/blob/main/Teams_Live_Translator_Colab_Free.ipynb) |

---

## 📖 團隊成員 3 步驟上手指南

### 第一步：開啟免費 T4 GPU（只需點一下，速度快 10 倍）
1. 點擊上方 **Open in Colab** 按鈕開啟筆記本。
2. 點左上角選單 **「執行階段」→「變更執行階段類型」→ 選擇 `T4 GPU` → 儲存**。

### 第二步：執行「步驟 1」安裝共用免費環境
- 點擊「**步驟 1**」左側播放鍵 ▶️（約 1.5～2 分鐘，自動安裝 `faster-whisper` 與本地開源中文模型 `Ollama + Qwen2.5`，每次開 Colab 只需跑一次）。

### 第三步：依需求執行「步驟 2A」或「步驟 2B」
- **要整理錄音／錄影檔** → 執行 **步驟 2A** → 點開下方出現的 `https://xxxx.gradio.live` 網址。
- **要開 Teams 即時翻譯字幕** → 執行 **步驟 2B** → 用 Windows 的 **Chrome / Edge** 打開出現的 `https://xxxx.trycloudflare.com` 網址：
  1. 點「**🎧 開始擷取 Teams 聲音**」
  2. 選「**整個螢幕（Entire Screen）**」並**務必勾選左下角「同時分享系統音訊」**（不會錄製畫面，只收聲音）
  3. 點右上角「**📌 彈出置頂浮動字幕**」，把字幕視窗擺在 Teams 畫面上方即可！

---

## 📚 團隊共用詞彙表（`glossary.txt` 自動同步）

本專案內建自動同步的 [**`glossary.txt`**](https://github.com/timmy0724-svg/voicenote-team/blob/main/glossary.txt)——**只要一人在 GitHub 網頁編輯並 Commit，全團隊的「步驟 2A 逐字稿」與「步驟 2B Teams 即時翻譯」就會自動套用**（已經在跑 Colab 的人只要點介面上的 **「🔄 重新同步」**，免重啟立即生效！）。

👉 **[點此直接在 GitHub 線上編輯 `glossary.txt`](https://github.com/timmy0724-svg/voicenote-team/edit/main/glossary.txt)**

### 支援 3 種超簡單寫法（每行一筆，`#` 開頭為註解）

```text
# 1. 純專有名詞／英文縮寫（加強 Whisper 辨識、保留英文原字）
Via
SI
API
OKR

# 2. 語音誤聽自動糾正（0 毫秒即時替換；多個誤聽用 | 分隔）
密亞 | 維亞 | 必亞 => Via
艾斯愛 | 埃斯愛 => SI
A批愛 | ㄟ批愛 => API

# 3. 指定翻譯與會議重點的統一用語
Via = Via（保留英文原名，不音譯）
SI = SI（系統整合商）
POC = POC（概念驗證）
```

> ⚠️ 注意：`voicenote-team` 為公開專案，請只將**非機密的通用專有名詞、縮寫與產品代號**加入 `glossary.txt`，切勿填入客戶個資、密碼或機密合約資訊。

---

## 💻 進階選用：Windows 原生 WASAPI 置頂字幕條

若開會時自己也需要分享螢幕、不想透過瀏覽器擷取系統音訊，可下載本專案的：
- [`teams_live_windows.py`](./teams_live_windows.py)
- [`start_teams_live.bat`](./start_teams_live.bat)

放在同一個資料夾後雙擊 `start_teams_live.bat`（自動透過 Windows WASAPI Loopback 抓取耳機／喇叭輸出，免安裝虛擬音效卡），貼上 Colab 產生的 `https://xxxx.trycloudflare.com` 網址即可使用。

---

## 🔒 隱私與費用說明

- **費用**：完全免費（使用 Google Colab 免費 T4 GPU 與開源模型，不需任何 API Key）。
- **隱私**：此 GitHub 專案僅存放公開程式碼與團隊詞彙表，**絕不儲存任何人的錄音、錄影或逐字稿**；每位同事都是在自己的 Google Colab 獨立空間運算，關閉分頁即自動清除。
