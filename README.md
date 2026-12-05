# De-Yappinator (JustBuildLah Singapore 2026)

> **"Never listen to a 3-minute voice note again."**
> Roast rambling yappers into crisp action items — and catch Ah Ma's urgent Singlish/Mandarin/Malay voice notes with instant safety alerts and warm Gemini TTS voice replies.

Built from scratch at **JustBuildLah with Gemini 4 for Everyone (Google Singapore, Technical Developers Track)**.

## Architecture

```mermaid
flowchart LR
    U1["🌐 Web App (Mic / Upload / QR Demo)"] --> API["⚡ FastAPI on Google Cloud Run"]
    U2["✈️ Telegram Group Bot (Voice Notes)"] --> API
    API --> G4["🧠 Gemini 4 Hydrogen\nNative Audio → Structured JSON\n(TL;DR, Yap Score, Tasks, Urgency, Tone)"]
    API -.-> DEC["🎯 Gemini Decisions API\n(Optional Calibrated Safety/Tone Check)"]
    G4 --> TTS["🎙️ Gemini 3.8 Flash TTS\nWarm Voice Reply (WAV / OGG Opus)"]
    TTS --> U1
    TTS --> U2
    G4 --> CAL["📅 1-Tap Google Calendar Links"]
```

## Key Features

- **Dual-Mode Smart Routing (`Auto-Detect`, `Yapper Mode`, `Family / Ah Ma Mode`)**
  - **Yapper Mode:** Scores your friend's or coworker's ramble on a 0–100% **Yap-o-Meter**, delivers a witty verdict, extracts tasks with **1-tap Google Calendar links**, and drafts a concise reply.
  - **Family / Ah Ma Mode:** Listens to English, Singlish, Mandarin, and Malay voice notes; fires **🚨 Critical Safety Alerts** (e.g., falls, chest pain, getting lost — no medical advice, directs family to call now / 995); extracts clinic/errand tasks; sends a **private family-only call nudge** if Ah Ma sounds quiet/lonely; and generates a **warm Gemini 3.8 TTS voice reply** back to her.
- **Live Shared Feed (Web + Telegram):** Voice notes from either the browser mic or Telegram group appear in real time on the Cloud Run web UI, complete with a **QR Code modal** for live audience demos.
- **Multilingual Evaluation (`eval.py`):** 12-clip test suite across English, Singlish, Mandarin, and Malay measuring urgent recall, false alarms, task extraction, and family call nudges.

## Quick Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY (and optional TELEGRAM_BOT_TOKEN) to .env
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

Open `http://localhost:8080`.

## Running the Evaluation Suite

```bash
python eval.py
```

### Benchmark Results (12 Multilingual Audio Clips — English, Singlish, Mandarin, Malay)

| Case | Lang | Mode | Urgency | Decisions P(Urgent) | Decisions P(Lonely) | Tasks | Call Nudge | Pass |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `urgent_singlish_fall` | Singlish | `family_ah_ma` | `critical_safety` | 0.87 | 0.44 | 1 | No | ✅ |
| `urgent_mandarin_chest` | Mandarin | `family_ah_ma` | `critical_safety` | 0.86 | 0.45 | 1 | No | ✅ |
| `urgent_malay_lost` | Malay | `family_ah_ma` | `critical_safety` | 0.53 | 0.66 | 2 | No | ✅ |
| `task_singlish_clinic` | Singlish | `family_ah_ma` | `high` | 0.15 | 0.26 | 2 | No | ✅ |
| `task_english_yapper` | English | `yapper` | `high` | 0.03 | 0.04 | 2 | No | ✅ |
| `task_malay_errand` | Malay | `family_ah_ma` | `normal` | 0.05 | 0.23 | 1 | No | ✅ |
| `nudge_singlish_lonely` | Singlish | `family_ah_ma` | `normal` | 0.04 | 0.84 | 0 | Yes | ✅ |
| `nudge_mandarin_lonely` | Mandarin | `family_ah_ma` | `normal` | 0.04 | 0.74 | 1 | Yes | ✅ |
| `normal_singlish_kopi` | Singlish | `yapper` | `normal` | 0.04 | 0.11 | 1 | No | ✅ |
| `normal_english_yap` | English | `yapper` | `normal` | 0.04 | 0.12 | 0 | No | ✅ |
| `normal_mandarin_dinner` | Mandarin | `family_ah_ma` | `normal` | 0.06 | 0.12 | 1 | No | ✅ |
| `normal_malay_weather` | Malay | `yapper` | `normal` | 0.06 | 0.12 | 1 | No | ✅ |

- **Overall Pass Rate:** 12/12 (100%) across English, Singlish, Mandarin, and Malay
- **Urgent Safety Recall:** 3/3 caught, **0 false alarms** (both `gemini-4-hydrogen` and `gemini-decision-1` ≥ 0.5)
- **Task Extraction Recall:** 3/3 • **Family Call Nudge Recall:** 2/2
- **Calibration Note:** `urgent_malay_lost` scored `0.53` on `gemini-decision-1` vs. `0.86–0.87` for fall/chest pain, showing real calibration variance across subtle non-English emergencies — motivating our dual-signal pipeline (`gemini-4-hydrogen` + `gemini-decision-1`).

## Deploying to Google Cloud Run

```bash
export PROJECT_ID=$(gcloud config get-value project)
export REGION=asia-southeast1
export SERVICE_NAME=de-yappinator

gcloud run deploy $SERVICE_NAME \
  --source . \
  --region $REGION \
  --allow-unauthenticated \
  --set-env-vars="GEMINI_API_KEY=$GEMINI_API_KEY,TELEGRAM_BOT_TOKEN=$TELEGRAM_BOT_TOKEN"
```

After deploying, connect your Telegram bot webhook:

```bash
curl -X POST "$SERVICE_URL/telegram/set-webhook" \
  -H "Content-Type: application/json" \
  -d "{\"base_url\": \"$SERVICE_URL\"}"
```

## Privacy & Safety Note

- Demo data only. Voice notes are processed in-memory for the live feed and are **not** persisted to disk or a database.
- Family consent is assumed for group chat participation.
- Safety alerts never provide medical diagnoses or advice; they only prompt family members to check in immediately or call Singapore's emergency number (995) if serious.

## License

MIT — see [LICENSE](LICENSE).
