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
    DECISIONS_MODEL,
    GEMINI_MODEL,
    IMAGE_MODEL,
    REPLY_PERSONAS,
    TTS_MODEL,
    analyze_voice_note,
    convert_to_browser_wav,
    estimate_audio_duration,
    generate_yapper_sticker,
    normalize_mime_type,
    rewrite_reply_for_persona,
    synthesize_voice_reply,
)
from services.store import (  # noqa: E402
    DEMO_SCRIPTS,
    add_note,
    cache_sample,
    get_audio_briefing,
    get_audio_reply,
    get_cached_sample,
    get_note,
    get_original_audio,
    get_sticker,
    list_notes,
    set_reply_audio,
    set_sticker,
)
from services.telegram_bot import (  # noqa: E402
    answer_callback_query,
    download_telegram_file,
    edit_reply_markup,
    format_telegram_card,
    get_bot_token,
    send_chat_action,
    send_message,
    send_photo,
    send_voice_reply,
    set_webhook,
)

app = FastAPI(title="De-Yappinator — Gemini 4 Audio Intelligence Console")
BASE_DIR = Path(__file__).parent
INDEX_HTML_PATH = BASE_DIR / "templates" / "index.html"
EVAL_RESULTS_PATH = BASE_DIR / "eval_results.json"
EVAL_AUDIO_DIR = BASE_DIR / "eval_audio_cache"
_inflight_callbacks: set[str] = set()
_completed_callbacks: set[str] = set()


def _tg_keyboard(note_id: str) -> Dict[str, Any]:
    def _p_btn(persona_key: str, idle_label: str) -> Dict[str, str]:
        cb = f"tts:{note_id}:{persona_key}"
        if cb in _inflight_callbacks:
            lbl = f"⏳ {idle_label}..."
        elif cb in _completed_callbacks:
            lbl = f"✅ {idle_label}"
        else:
            lbl = idle_label
        return {"text": lbl, "callback_data": cb}

    stk_key = f"sticker:{note_id}"
    if stk_key in _inflight_callbacks:
        stk_lbl = "⏳ Printing Nano Banana Badge..."
    elif stk_key in _completed_callbacks:
        stk_lbl = "✅ Badge Printed (Tap to Resend)"
    else:
        stk_lbl = "🏷️ Print Yapper Trophy Badge (Nano Banana 2.1)"

    return {
        "inline_keyboard": [
            [_p_btn("warm_grandchild", "👵 Warm Reply"), _p_btn("savage_roast", "🔥 Roast Reply")],
            [_p_btn("radio_1980s", "📻 80s Radio"), _p_btn("corporate_polite", "💼 Corporate")],
            [{"text": stk_lbl, "callback_data": stk_key}],
        ]
    }


class ReplyRequest(BaseModel):
    text: Optional[str] = None
    persona: Optional[str] = None
    rewrite: bool = False
    send_to_telegram: bool = False


class StickerRequest(BaseModel):
    send_to_telegram: bool = False


class WebhookSetupRequest(BaseModel):
    base_url: str


def _synthesize_outputs_for_analysis(analysis: Dict[str, Any]) -> tuple[Optional[bytes], str, str, Optional[bytes], str, float]:
    """Generate both the 5s speed-briefing AND the suggested voice reply via Gemini 3.8 TTS."""
    is_ah_ma = analysis.get("mode_detected") == "family_ah_ma"
    default_persona = "warm_grandchild" if is_ah_ma else "savage_roast"
    p_cfg = REPLY_PERSONAS[default_persona]

    reply_bytes = None
    reply_mime = "audio/wav"
    if analysis.get("suggested_reply_text"):
        try:
            reply_bytes, reply_mime = synthesize_voice_reply(
                text=analysis["suggested_reply_text"],
                style=analysis.get("reply_voice_style") or p_cfg["style"],
                voice=p_cfg["voice"],
            )
        except Exception as e:
            analysis["tts_warning"] = str(e)

    briefing_bytes = None
    briefing_mime = "audio/wav"
    briefing_dur = 4.0
    briefing_text = analysis.get("briefing_script") or analysis.get("tldr")
    if briefing_text:
        try:
            brief_style = (
                "calm, crisp, caring family briefing voice, brisk clear pace"
                if is_ah_ma
                else "snappy, fast, upbeat newsflash anchor delivering a 5-second TLDR"
            )
            briefing_bytes, briefing_mime = synthesize_voice_reply(
                text=briefing_text,
                style=brief_style,
                voice="Charon" if not is_ah_ma else "Kore",
            )
            briefing_dur = estimate_audio_duration(briefing_bytes, briefing_mime)
        except Exception:
            pass

    return reply_bytes, reply_mime, default_persona, briefing_bytes, briefing_mime, briefing_dur


@app.get("/healthz")
@app.get("/api/health")
def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "telegram_configured": bool(get_bot_token()),
        "models": {
            "audio": GEMINI_MODEL,
            "decisions": DECISIONS_MODEL,
            "tts": TTS_MODEL,
            "image": IMAGE_MODEL,
        },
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


@app.get("/api/eval-audio/{case_id}")
def api_eval_audio(case_id: str) -> Response:
    """Stream any of the 12 multilingual eval audio clips (generates on-the-fly if not cached)."""
    safe_id = "".join(ch for ch in case_id if ch.isalnum() or ch in {"_", "-"})
    wav_path = EVAL_AUDIO_DIR / f"{safe_id}.wav"
    if wav_path.exists():
        return Response(content=wav_path.read_bytes(), media_type="audio/wav")

    # Lazy fallback for Cloud Run containers where eval_audio_cache isn't baked in
    try:
        import eval as eval_mod

        case = next((c for c in eval_mod.TEST_CASES if c["id"] == safe_id), None)
        if not case:
            raise HTTPException(status_code=404, detail="Eval clip not found")
        wav_bytes, mime = synthesize_voice_reply(text=case["text"], style=case["style"], voice=case["voice"])
        EVAL_AUDIO_DIR.mkdir(exist_ok=True)
        wav_path.write_bytes(wav_bytes)
        return Response(content=wav_bytes, media_type=mime)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/feed")
def api_feed() -> Dict[str, Any]:
    notes = list_notes()
    leaderboard_map: Dict[str, Dict[str, Any]] = {}
    urgent_count = 0
    tasks_count = 0
    yap_scores: List[int] = []
    total_saved = 0.0

    for n in notes:
        a = n.get("analysis") or {}
        if a.get("urgency") == "critical_safety":
            urgent_count += 1
        tasks_count += len(a.get("tasks") or [])
        total_saved += float(n.get("seconds_saved") or 0.0)
        score = int(a.get("yap_score") or 0)
        yap_scores.append(score)
        sender = n.get("sender") or "Speaker"
        if sender not in leaderboard_map or score > leaderboard_map[sender]["yap_score"]:
            leaderboard_map[sender] = {
                "sender": sender,
                "yap_score": score,
                "mode": a.get("mode_detected", "yapper"),
                "verdict": a.get("sticker_title") or a.get("yap_verdict", ""),
                "source": n.get("source", "web"),
            }

    leaderboard = sorted(leaderboard_map.values(), key=lambda x: x["yap_score"], reverse=True)[:5]
    avg_yap = round(sum(yap_scores) / len(yap_scores)) if yap_scores else 0

    return {
        "notes": notes,
        "leaderboard": leaderboard,
        "personas": {k: {"label": v["label"], "short": v["short"]} for k, v in REPLY_PERSONAS.items()},
        "stats": {
            "total_notes": len(notes),
            "urgent_caught": urgent_count,
            "tasks_extracted": tasks_count,
            "avg_yap_score": avg_yap,
            "total_seconds_saved": round(total_saved, 1),
        },
        "demos": {k: {"label": v["label"], "mode": v["mode"]} for k, v in DEMO_SCRIPTS.items()},
    }


@app.get("/api/original/{note_id}")
def api_original(note_id: str) -> Response:
    audio = get_original_audio(note_id)
    if not audio:
        raise HTTPException(status_code=404, detail="Original audio not found")
    return Response(content=audio[0], media_type=audio[1])


@app.get("/api/audio/{note_id}")
def api_audio(note_id: str) -> Response:
    audio = get_audio_reply(note_id)
    if not audio:
        raise HTTPException(status_code=404, detail="Audio reply not found")
    return Response(content=audio[0], media_type=audio[1])


@app.get("/api/briefing/{note_id}")
def api_briefing(note_id: str) -> Response:
    audio = get_audio_briefing(note_id)
    if not audio:
        raise HTTPException(status_code=404, detail="5s audio briefing not found")
    return Response(content=audio[0], media_type=audio[1])


@app.get("/api/sticker/{note_id}")
def api_get_sticker(note_id: str) -> Response:
    img = get_sticker(note_id)
    if not img:
        raise HTTPException(status_code=404, detail="Sticker not generated yet")
    return Response(content=img[0], media_type=img[1])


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
        reply_bytes, reply_mime, persona, brief_bytes, brief_mime, brief_dur = (
            _synthesize_outputs_for_analysis(analysis) if auto_tts else (None, "audio/wav", "warm_grandchild", None, "audio/wav", 4.0)
        )
        orig_play_bytes, orig_play_mime = convert_to_browser_wav(audio_bytes, mime_type)
        return add_note(
            source="web",
            sender=sender,
            analysis=analysis,
            original_audio_bytes=orig_play_bytes,
            original_mime=orig_play_mime,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
            reply_persona=persona,
            briefing_audio_bytes=brief_bytes,
            briefing_mime=brief_mime,
            briefing_duration_s=brief_dur,
        )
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
        reply_bytes, reply_mime, persona, brief_bytes, brief_mime, brief_dur = _synthesize_outputs_for_analysis(analysis)
        return add_note(
            source="demo",
            sender=demo["sender"],
            analysis=analysis,
            original_audio_bytes=audio_bytes,
            original_mime=mime_type,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
            reply_persona=persona,
            briefing_audio_bytes=brief_bytes,
            briefing_mime=brief_mime,
            briefing_duration_s=brief_dur,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reply/{note_id}")
async def api_reply(note_id: str, req: ReplyRequest) -> Dict[str, Any]:
    note = get_note(note_id)
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    try:
        persona_key = req.persona if req.persona in REPLY_PERSONAS else note.get("reply_persona", "warm_grandchild")
        p_cfg = REPLY_PERSONAS[persona_key]
        if req.rewrite:
            reply_text = rewrite_reply_for_persona(note["sender"], note["analysis"], persona_key)
        else:
            reply_text = (req.text or "").strip() or note["analysis"].get("suggested_reply_text") or "Got your voice note!"

        wav_bytes, mime_type = synthesize_voice_reply(
            text=reply_text,
            style=p_cfg["style"],
            voice=p_cfg["voice"],
        )
        note["analysis"]["suggested_reply_text"] = reply_text
        updated = set_reply_audio(note_id, wav_bytes, mime_type, persona=persona_key)

        if req.send_to_telegram and note.get("chat_id") and get_bot_token():
            await send_voice_reply(
                chat_id=note["chat_id"],
                wav_bytes=wav_bytes,
                caption=f"🎙️ [{p_cfg['short']}] {reply_text}",
            )
        return updated or note
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sticker/{note_id}")
async def api_create_sticker(note_id: str, req: StickerRequest) -> Dict[str, Any]:
    note = get_note(note_id)
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    try:
        a = note["analysis"]
        img_bytes, mime_type = generate_yapper_sticker(
            sender=note["sender"],
            mode=a.get("mode_detected", "yapper"),
            yap_score=int(a.get("yap_score") or 50),
            sticker_title=a.get("sticker_title") or "CERTIFIED YAPPER",
            tldr=a.get("tldr") or "",
        )
        updated = set_sticker(note_id, img_bytes, mime_type)

        if req.send_to_telegram and note.get("chat_id") and get_bot_token():
            await send_photo(
                chat_id=note["chat_id"],
                img_bytes=img_bytes,
                caption=f"🏷️ {a.get('sticker_title', 'DE-YAPPINATOR')} • {note['sender']} ({a.get('yap_score', 0)}% Yap)",
                mime_type=mime_type,
            )
        return updated or note
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/telegram/set-webhook")
async def api_set_webhook(req: WebhookSetupRequest) -> Dict[str, Any]:
    base = req.base_url.rstrip("/")
    return await set_webhook(f"{base}/telegram/webhook")


@app.post("/telegram/webhook")
async def telegram_webhook(request: Request) -> Dict[str, Any]:
    if not get_bot_token():
        return {"ok": False, "error": "TELEGRAM_BOT_TOKEN not set"}

    update = await request.json()

    # 1. Handle inline button taps with dedupe lock + instant button progress + chat action
    callback = update.get("callback_query")
    if callback:
        cb_id = callback["id"]
        cb_data = callback.get("data", "")
        chat_id = callback["message"]["chat"]["id"]
        cb_msg_id = callback["message"]["message_id"]

        if cb_data in _inflight_callbacks:
            await answer_callback_query(cb_id, "⏳ Already working on it — hang tight!")
            return {"ok": True}

        if cb_data.startswith("tts:"):
            parts = cb_data.split(":")
            note_id = parts[1]
            persona_key = parts[2] if len(parts) > 2 and parts[2] in REPLY_PERSONAS else None
            note = get_note(note_id)
            if not note:
                await answer_callback_query(cb_id, "Note expired — forward the voice note again.")
                return {"ok": True}

            persona_key = persona_key or note.get("reply_persona", "warm_grandchild")
            p_cfg = REPLY_PERSONAS[persona_key]
            _inflight_callbacks.add(cb_data)
            await answer_callback_query(cb_id, f"🎙️ Generating {p_cfg['short']} voice reply (~4s)...")
            await edit_reply_markup(chat_id, cb_msg_id, _tg_keyboard(note_id))
            await send_chat_action(chat_id, "record_voice")
            try:
                reply_text = rewrite_reply_for_persona(note["sender"], note["analysis"], persona_key)
                wav_bytes, mime = synthesize_voice_reply(
                    text=reply_text,
                    style=p_cfg["style"],
                    voice=p_cfg["voice"],
                )
                note["analysis"]["suggested_reply_text"] = reply_text
                set_reply_audio(note_id, wav_bytes, mime, persona=persona_key)
                await send_voice_reply(
                    chat_id=chat_id,
                    wav_bytes=wav_bytes,
                    caption=f"🎙️ [{p_cfg['short']}] {reply_text}",
                )
                _completed_callbacks.add(cb_data)
            finally:
                _inflight_callbacks.discard(cb_data)
                await edit_reply_markup(chat_id, cb_msg_id, _tg_keyboard(note_id))

        elif cb_data.startswith("sticker:"):
            note_id = cb_data.split(":", 1)[1]
            note = get_note(note_id)
            if not note:
                await answer_callback_query(cb_id, "Note expired — forward the voice note again.")
                return {"ok": True}

            _inflight_callbacks.add(cb_data)
            await answer_callback_query(cb_id, "🍌 Printing your Nano Banana 2.1 badge (~5s)...")
            await edit_reply_markup(chat_id, cb_msg_id, _tg_keyboard(note_id))
            await send_chat_action(chat_id, "upload_photo")
            try:
                existing = get_sticker(note_id)
                if existing:
                    img_bytes, mime = existing
                else:
                    a = note["analysis"]
                    img_bytes, mime = generate_yapper_sticker(
                        sender=note["sender"],
                        mode=a.get("mode_detected", "yapper"),
                        yap_score=int(a.get("yap_score") or 50),
                        sticker_title=a.get("sticker_title") or "CERTIFIED YAPPER",
                        tldr=a.get("tldr") or "",
                    )
                    set_sticker(note_id, img_bytes, mime)
                await send_photo(
                    chat_id=chat_id,
                    img_bytes=img_bytes,
                    caption=f"🏷️ {note['analysis'].get('sticker_title', 'YAP BADGE')} — {note['sender']} ({note['analysis'].get('yap_score', 0)}% Yap)",
                    mime_type=mime,
                )
                _completed_callbacks.add(cb_data)
            finally:
                _inflight_callbacks.discard(cb_data)
                await edit_reply_markup(chat_id, cb_msg_id, _tg_keyboard(note_id))
        return {"ok": True}

    message = update.get("message") or update.get("edited_message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    msg_id = message.get("message_id")
    sender_obj = message.get("from") or {}
    sender_name = sender_obj.get("first_name") or sender_obj.get("username") or "Family Member"
    text = (message.get("text") or "").strip()

    if text.startswith("/start"):
        await send_message(
            chat_id,
            "🎛️ <b>De-Yappinator OP-4 Console is live!</b>\n"
            "Drop any voice note here (English, Singlish, Mandarin, or Malay). I'll compress it to a 5s TL;DR, "
            "flag urgent Ah Ma safety alerts, extract tasks with Calendar links, send Gemini 3.8 TTS replies, "
            "and print custom Nano Banana 2.1 Yapper Badges!\n\n"
            "Use /summary anytime for today's digest.",
            reply_to_message_id=msg_id,
        )
        return {"ok": True}

    if text.startswith("/summary"):
        notes = list_notes()
        urgent_cnt = sum(1 for n in notes if n["analysis"].get("urgency") == "critical_safety")
        task_cnt = sum(len(n["analysis"].get("tasks") or []) for n in notes)
        saved_s = round(sum(float(n.get("seconds_saved") or 0) for n in notes))
        lines = [f"📊 <b>Today's Digest:</b> {len(notes)} notes • {urgent_cnt} urgent • {task_cnt} tasks • {saved_s}s reclaimed\n"]
        for n in notes[:8]:
            a = n["analysis"]
            icon = "🚨" if a.get("urgency") == "critical_safety" else ("👵" if a.get("mode_detected") == "family_ah_ma" else "🎤")
            lines.append(f"{icon} <b>{n['sender']}:</b> {a.get('tldr', '')}")
        await send_message(chat_id, "\n".join(lines), reply_to_message_id=msg_id)
        return {"ok": True}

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
        reply_bytes, reply_mime, persona, brief_bytes, brief_mime, brief_dur = _synthesize_outputs_for_analysis(analysis)
        orig_play_bytes, orig_play_mime = convert_to_browser_wav(audio_bytes, mime_type)
        note = add_note(
            source="telegram",
            sender=sender_name,
            analysis=analysis,
            chat_id=chat_id,
            original_audio_bytes=orig_play_bytes,
            original_mime=orig_play_mime,
            reply_audio_bytes=reply_bytes,
            reply_mime=reply_mime,
            reply_persona=persona,
            briefing_audio_bytes=brief_bytes,
            briefing_mime=brief_mime,
            briefing_duration_s=brief_dur,
        )

        card_html = format_telegram_card(sender_name, analysis)
        await send_message(chat_id, card_html, reply_to_message_id=msg_id, reply_markup=_tg_keyboard(note["id"]))
    except Exception as e:
        await send_message(chat_id, f"⚠️ Could not process voice note: {e}", reply_to_message_id=msg_id)

    return {"ok": True}
