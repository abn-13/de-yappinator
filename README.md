# De-Yappinator (JustBuildLah Singapore 2026)

> **"Never listen to a 3-minute voice note again."**
> Roast rambling yappers into crisp action items — and catch Ah Ma's urgent Singlish/Mandarin/Malay voice notes with instant safety alerts and warm Gemini TTS voice replies.

Built from scratch at **JustBuildLah with Gemini 4 for Everyone (Google Singapore, Technical Developers Track)**.

- **Live Cloud Run App:** https://de-yappinator-494890693691.asia-southeast1.run.app
- **GitHub Repository:** https://github.com/abn-13/de-yappinator

## Architecture (4-Model Gemini Pipeline)

```mermaid
flowchart LR
    U1["🎛️ OP-4 Web Console (Mic / Upload / QR Demo)"] --> API["⚡ FastAPI on Google Cloud Run"]
    U2["✈️ Telegram Group Bot (Voice Notes)"] --> API
    API --> G4["🧠 1. Gemini 4 Hydrogen\nNative Audio → Structured JSON\n(TL;DR, Fluff/Signal X-Ray, Yap Score, Tasks, Urgency)"]
    API --> DEC["🎯 2. Gemini Decisions 1\nCalibrated P(Urgent) & P(Lonely) on Raw Audio"]
    G4 --> TTS["🎙️ 3. Gemini 3.8 Flash TTS\n5s Speed-Briefing + 4 Voice Reply Personas"]
    G4 --> NB["🍌 4. Gemini Nano Banana 2.1\nCustom Die-Cut Yapper / Family Trophy Badges"]
    TTS --> U1
    TTS --> U2
    NB --> U1
    NB --> U2
    G4 --> CAL["📅 1-Tap Google Calendar Links"]
```

## Key Features

- **Teenage Engineering OP-4 Tactile Audio Console UI:** Recessed OLED oscilloscope waveform, color-coded rotary session counters (including **Seconds of Life Reclaimed**), analog backlit VU needle meters, and serrated thermal paper receipts.
- **Live Fluff vs. Signal X-Ray Transcript:** Visually strikes out rambling fluff and highlights real tasks and urgent safety cues.
- **5-Second De-Yapped Speed Briefing + Time Reclaimed:** Compresses long voice notes into a punchy 5-second audio briefing via **Gemini 3.8 Flash TTS** and tracks exact seconds saved.
- **4-Persona Gemini 3.8 TTS Reply Deck:** Switch voice reply styles on the fly (`Warm Grandchild`, `Savage Roast Host`, `1980s Radio Anchor`, `Ultra-Polite Corporate`) and send native OGG/Opus voice bubbles straight back to Telegram.
- **Nano Banana 2.1 Custom Trophy Badges:** Generates custom die-cut Yapper / Family care stickers right onto the thermal receipt or straight into your Telegram group.
- **Playable Lab Evals Tab:** Judges can listen directly to all 12 Singlish, Mandarin, Malay, and English evaluation clips alongside calibrated `gemini-decision-1` scores.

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
