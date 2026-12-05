import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

load_dotenv()

from services.gemini_audio import (  # noqa: E402
    GEMINI_MODEL,
    TTS_MODEL,
    analyze_voice_note,
    normalize_mime_type,
    synthesize_voice_reply,
)
from services.store import (  # noqa: E402
    DEMO_SCRIPTS,
    add_note,
    cache_sample,
    get_audio_reply,
    get_cached_sample,
    get_note,
    list_notes,
    set_reply_audio,
)
from services.telegram_bot import (  # noqa: E402
    answer_callback_query,
    download_telegram_file,
    format_telegram_card,
    get_bot_token,
    send_message,
    send_voice_reply,
    set_webhook,
)

app = FastAPI(title="De-Yappinator — Gemini 4 Voice Note Assistant")
INDEX_HTML_PATH = Path(__file__).parent / "templates" / "index.html"
EVAL_RESULTS_PATH = Path(__file__).parent / "eval_results.json"


class ReplyRequest(BaseModel):
    text: str
    style: Optional[str] = None
    voice: Optional[str] = "Kore"
    send_to_telegram: bool = False


class WebhookSetupRequest(BaseModel):
    base_url: str


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "telegram_configured": bool(get_bot_token()),
        "model": GEMINI_MODEL,
        "tts_model": TTS_MODEL,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/evals")
def api_evals() -> Dict[str, Any]:
    if not EVAL_RESULTS_PATH.exists():
        return {"ready": False, "message": "Run `python eval.py` to populate benchmark results."}
    try:
        data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        data["ready"] = True
        return data
    except Exception as e:
        return {"ready": False, "message": str(e)}


@app.get("/api/feed")
def api_feed() -> Dict[str, Any]:
    notes = list_notes()
    # Build live Top Yappers Leaderboard + session stats
    leaderboard_map: Dict[str, Dict[str, Any]] = {}
    urgent_count = 0
    tasks_count = 0
    yap_scores: List[int] = []

    for n in notes:
        a = n.get("analysis") or {}
        if a.get("urgency") == "critical_safety":
            urgent_count += 1
        tasks_count += len(a.get("tasks") or [])
        score = int(a.get("yap_score") or 0)
        yap_scores.append(score)
        sender = n.get("sender") or "Speaker"
        if sender not in leaderboard_map or score > leaderboard_map[sender]["yap_score"]:
            leaderboard_map[sender] = {
                "sender": sender,
                "yap_score": score,
                "mode": a.get("mode_detected", "yapper"),
                "verdict": a.get("yap_verdict", ""),
                "source": n.get("source", "web"),
            }

    leaderboard = sorted(leaderboard_map.values(), key=lambda x: x["yap_score"], reverse=True)[:5]
    avg_yap = round(sum(yap_scores) / len(yap_scores)) if yap_scores else 0

    return {
        "notes": notes,
        "leaderboard": leaderboard,
        "stats": {
            "total_notes": len(notes),
            "urgent_caught": urgent_count,
            "tasks_extracted": tasks_count,
            "avg_yap_score": avg_yap,
        },
        "demos": {k: {"label": v["label"], "mode": v["mode"]} for k, v in DEMO_SCRIPTS.items()},
    }


@app.get("/api/audio/{note_id}")
def api_audio(note_id: str) -> Response:
    audio = get_audio_reply(note_id)
    if not audio:
        raise HTTPException(status_code=404, detail="Audio reply not found")
    audio_bytes, mime_type = audio
    return Response(content=audio_bytes, media_type=mime_type)


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    sender: str = Form("Live Speaker"),
    auto_tts: bool = Form(True),
) -> Dict[str, Any]:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    mime_type = normalize_mime_type(file.content_type, file.filename or "")
    try:
        analysis = analyze_voice_note(
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            mode_override=mode,
            sender_name=sender,
        )
        reply_bytes = None
        reply_mime = "audio/wav"
        if auto_tts and analysis.get("suggested_reply_text"):
            try:
                reply_bytes, reply_mime = synthesize_voice_reply(
                    text=analysis["suggested_reply_text"],
                    style=analysis.get("reply_voice_style", "warm, friendly conversational tone"),
                    voice="Kore",
                )
            except Exception as tts_err:
                analysis["tts_warning"] = str(tts_err)

        note = add_note(
            source="web",
            sender=sender,
            analysis=analysis,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
        )
        return note
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/demo/{sample_id}")
async def api_demo(sample_id: str) -> Dict[str, Any]:
    demo = DEMO_SCRIPTS.get(sample_id)
    if not demo:
        raise HTTPException(status_code=404, detail="Unknown demo sample ID")

    try:
        cached = get_cached_sample(sample_id)
        if cached:
            audio_bytes, mime_type = cached
        else:
            audio_bytes, mime_type = synthesize_voice_reply(
                text=demo["text"],
                style=demo["style"],
                voice=demo["voice"],
            )
            cache_sample(sample_id, audio_bytes, mime_type)

        analysis = analyze_voice_note(
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            mode_override=demo["mode"],
            sender_name=demo["sender"],
        )
        reply_bytes, reply_mime = synthesize_voice_reply(
            text=analysis["suggested_reply_text"],
            style=analysis.get("reply_voice_style", "warm, reassuring Singaporean family tone"),
            voice="Kore",
        )
        note = add_note(
            source="demo",
            sender=demo["sender"],
            analysis=analysis,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
        )
        return note
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reply/{note_id}")
async def api_reply(note_id: str, req: ReplyRequest) -> Dict[str, Any]:
    note = get_note(note_id)
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    try:
        style = req.style or note["analysis"].get("reply_voice_style", "warm, friendly conversational tone")
        wav_bytes, mime_type = synthesize_voice_reply(text=req.text, style=style, voice=req.voice or "Kore")
        note["analysis"]["suggested_reply_text"] = req.text
        updated = set_reply_audio(note_id, wav_bytes, mime_type)

        if req.send_to_telegram and note.get("chat_id") and get_bot_token():
            await send_voice_reply(
                chat_id=note["chat_id"],
                wav_bytes=wav_bytes,
                caption=f"🎙️ Voice reply: {req.text}",
            )
        return updated or note
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/telegram/set-webhook")
async def api_set_webhook(req: WebhookSetupRequest) -> Dict[str, Any]:
    base = req.base_url.rstrip("/")
    webhook_url = f"{base}/telegram/webhook"
    return await set_webhook(webhook_url)


@app.post("/telegram/webhook")
async def telegram_webhook(request: Request) -> Dict[str, Any]:
    if not get_bot_token():
        return {"ok": False, "error": "TELEGRAM_BOT_TOKEN not set"}

    update = await request.json()

    # 1. Handle inline button tap: "Send Voice Reply"
    callback = update.get("callback_query")
    if callback:
        cb_id = callback["id"]
        cb_data = callback.get("data", "")
        chat_id = callback["message"]["chat"]["id"]
        if cb_data.startswith("tts:"):
            note_id = cb_data.split(":", 1)[1]
            note = get_note(note_id)
            if note:
                await answer_callback_query(cb_id, "Sending warm voice reply...")
                audio = get_audio_reply(note_id)
                if audio:
                    wav_bytes, _ = audio
                else:
                    wav_bytes, mime = synthesize_voice_reply(
                        text=note["analysis"]["suggested_reply_text"],
                        style=note["analysis"].get("reply_voice_style", "warm, reassuring tone"),
                    )
                    set_reply_audio(note_id, wav_bytes, mime)
                await send_voice_reply(
                    chat_id=chat_id,
                    wav_bytes=wav_bytes,
                    caption=f"🎙️ {note['analysis']['suggested_reply_text']}",
                )
            else:
                await answer_callback_query(cb_id, "Note expired from memory.")
        return {"ok": True}

    message = update.get("message") or update.get("edited_message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    msg_id = message.get("message_id")
    sender_obj = message.get("from") or {}
    sender_name = sender_obj.get("first_name") or sender_obj.get("username") or "Family Member"
    text = (message.get("text") or "").strip()

    # 2. Commands: /start and /summary
    if text.startswith("/start"):
        await send_message(
            chat_id,
            "👋 <b>De-Yappinator is live!</b>\n"
            "Send any voice note here (English, Singlish, Mandarin, or Malay). I'll de-yap it into a TL;DR, "
            "flag urgent Ah Ma safety alerts, extract tasks with Calendar links, and let you send a 1-tap Gemini TTS voice reply.\n\n"
            "Use /summary anytime for today's digest.",
            reply_to_message_id=msg_id,
        )
        return {"ok": True}

    if text.startswith("/summary"):
        notes = list_notes()
        urgent_cnt = sum(1 for n in notes if n["analysis"].get("urgency") == "critical_safety")
        task_cnt = sum(len(n["analysis"].get("tasks") or []) for n in notes)
        lines = [f"📊 <b>Today's Digest:</b> {len(notes)} voice notes • {urgent_cnt} urgent • {task_cnt} tasks\n"]
        for n in notes[:8]:
            a = n["analysis"]
            icon = "🚨" if a.get("urgency") == "critical_safety" else ("👵" if a.get("mode_detected") == "family_ah_ma" else "🎤")
            lines.append(f"{icon} <b>{n['sender']}:</b> {a.get('tldr', '')}")
        await send_message(chat_id, "\n".join(lines), reply_to_message_id=msg_id)
        return {"ok": True}

    # 3. Voice note or audio attachment
    voice = message.get("voice") or message.get("audio")
    if not voice:
        return {"ok": True}

    try:
        audio_bytes, file_path = await download_telegram_file(voice["file_id"])
        mime_type = normalize_mime_type(voice.get("mime_type"), file_path)
        analysis = analyze_voice_note(
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            mode_override="auto",
            sender_name=sender_name,
        )

        # Pre-generate the warm TTS reply so 1-tap button & Web UI are instant
        reply_bytes = None
        reply_mime = "audio/wav"
        if analysis.get("suggested_reply_text"):
            try:
                reply_bytes, reply_mime = synthesize_voice_reply(
                    text=analysis["suggested_reply_text"],
                    style=analysis.get("reply_voice_style", "warm, reassuring Singaporean family tone"),
                )
            except Exception:
                pass

        note = add_note(
            source="telegram",
            sender=sender_name,
            analysis=analysis,
            chat_id=chat_id,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
        )

        card_html = format_telegram_card(sender_name, analysis)
        reply_markup = {
            "inline_keyboard": [
                [{"text": "🎙️ Send Warm Voice Reply (Gemini TTS)", "callback_data": f"tts:{note['id']}"}]
            ]
        }
        await send_message(chat_id, card_html, reply_to_message_id=msg_id, reply_markup=reply_markup)
    except Exception as e:
        await send_message(chat_id, f"⚠️ Could not process voice note: {e}", reply_to_message_id=msg_id)

    return {"ok": True}
