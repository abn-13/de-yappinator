import html
import os
from typing import Any, Dict, Optional

import httpx

from services.gemini_audio import wav_to_ogg_opus


def get_bot_token() -> str:
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()


def _api_url(method: str) -> str:
    token = get_bot_token()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured.")
    return f"https://api.telegram.org/bot{token}/{method}"


async def download_telegram_file(file_id: str) -> tuple[bytes, str]:
    """Download a voice/audio file from Telegram servers."""
    token = get_bot_token()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(_api_url("getFile"), params={"file_id": file_id})
        resp.raise_for_status()
        file_path = resp.json()["result"]["file_path"]
        file_url = f"https://api.telegram.org/file/bot{token}/{file_path}"
        dl = await client.get(file_url)
        dl.raise_for_status()
        return dl.content, file_path


async def send_message(
    chat_id: int,
    text: str,
    reply_to_message_id: Optional[int] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id
    if reply_markup:
        payload["reply_markup"] = reply_markup
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(_api_url("sendMessage"), json=payload)
        resp.raise_for_status()
        return resp.json()


async def send_voice_reply(
    chat_id: int,
    wav_bytes: bytes,
    caption: Optional[str] = None,
    reply_to_message_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Send a Gemini TTS reply as a native Telegram voice bubble (OGG/Opus) or WAV fallback."""
    ogg_bytes = wav_to_ogg_opus(wav_bytes)
    data: Dict[str, Any] = {"chat_id": str(chat_id)}
    if caption:
        data["caption"] = caption[:1000]
    if reply_to_message_id:
        data["reply_to_message_id"] = str(reply_to_message_id)

    async with httpx.AsyncClient(timeout=30.0) as client:
        if ogg_bytes:
            files = {"voice": ("reply.ogg", ogg_bytes, "audio/ogg")}
            resp = await client.post(_api_url("sendVoice"), data=data, files=files)
        else:
            files = {"audio": ("reply.wav", wav_bytes, "audio/wav")}
            resp = await client.post(_api_url("sendAudio"), data=data, files=files)
        resp.raise_for_status()
        return resp.json()


async def send_photo(
    chat_id: int,
    img_bytes: bytes,
    caption: Optional[str] = None,
    mime_type: str = "image/png",
) -> Dict[str, Any]:
    """Send a Nano Banana 2.1 trophy badge sticker to Telegram."""
    data: Dict[str, Any] = {"chat_id": str(chat_id)}
    if caption:
        data["caption"] = caption[:1000]
    files = {"photo": ("yapper_badge.png", img_bytes, mime_type)}
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(_api_url("sendPhoto"), data=data, files=files)
        resp.raise_for_status()
        return resp.json()


async def answer_callback_query(callback_query_id: str, text: str = "Done!") -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        await client.post(
            _api_url("answerCallbackQuery"),
            json={"callback_query_id": callback_query_id, "text": text},
        )


async def send_chat_action(chat_id: int, action: str) -> None:
    """Show native Telegram typing/recording/uploading indicator immediately."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                _api_url("sendChatAction"),
                json={"chat_id": chat_id, "action": action},
            )
    except Exception:
        pass


async def edit_reply_markup(chat_id: int, message_id: int, reply_markup: Dict[str, Any]) -> None:
    """Update inline button text immediately so users see progress and don't double-click."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                _api_url("editMessageReplyMarkup"),
                json={"chat_id": chat_id, "message_id": message_id, "reply_markup": reply_markup},
            )
    except Exception:
        pass


async def set_webhook(webhook_url: str) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(_api_url("setWebhook"), json={"url": webhook_url})
        resp.raise_for_status()
        return resp.json()


def format_telegram_card(sender: str, analysis: Dict[str, Any]) -> str:
    """Format the structured Gemini analysis as a crisp Telegram HTML card."""
    e = html.escape
    mode = analysis.get("mode_detected", "yapper")
    urgency = analysis.get("urgency", "normal")
    lines = []

    if urgency == "critical_safety":
        alert = analysis.get("safety_alert") or "Urgent safety issue detected. Please call immediately (or 995 if serious)."
        lines.append(f"🚨 <b>URGENT SAFETY ALERT — {e(sender)}</b>")
        lines.append(f"<b>{e(alert)}</b>\n")
    elif mode == "family_ah_ma":
        lines.append(f"👵 <b>Family Voice Note — {e(sender)}</b> ({e(analysis.get('language_detected', ''))})")
    else:
        yap = analysis.get("yap_score", 0)
        award = analysis.get("sticker_title") or "DE-YAPPED"
        lines.append(f"🎛️ <b>{e(award)} — {e(sender)}</b> • <b>{yap}% Yap</b>")

    lines.append(f"<b>TL;DR:</b> {e(analysis.get('tldr', ''))}")

    verdict = analysis.get("yap_verdict")
    if verdict:
        icon = "💬" if mode == "family_ah_ma" else "🔥"
        lines.append(f"{icon} <i>{e(verdict)}</i>")

    tasks = analysis.get("tasks") or []
    if tasks:
        lines.append("\n<b>✅ Action Items:</b>")
        for t in tasks:
            meta = []
            if t.get("owner"):
                meta.append(t["owner"])
            if t.get("due_date"):
                meta.append(t["due_date"])
            suffix = f" ({e(' • '.join(meta))})" if meta else ""
            cal_url = t.get("calendar_url")
            cal_link = f' — <a href="{e(cal_url)}">📅 Add to Calendar</a>' if cal_url else ""
            lines.append(f"• {e(t.get('title', ''))}{suffix}{cal_link}")

    nudge = analysis.get("family_call_nudge")
    if nudge:
        lines.append(f"\n💛 <i>Family nudge: {e(nudge)}</i>")

    reply_text = analysis.get("suggested_reply_text")
    if reply_text:
        lines.append(f"\n🎙️ <b>Suggested Voice Reply:</b>\n“{e(reply_text)}”")

    return "\n".join(lines)
