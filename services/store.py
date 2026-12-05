import base64
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Thread-safe in-memory store for the live shared feed (Web + Telegram)
_lock = threading.Lock()
_notes: List[Dict[str, Any]] = []
_audio_replies: Dict[str, tuple[bytes, str]] = {}
_sample_clips: Dict[str, tuple[bytes, str]] = {}

MAX_NOTES = 40

DEMO_SCRIPTS: Dict[str, Dict[str, str]] = {
    "yapper_saad": {
        "label": "🎤 The 3-Min Yapper (Coworker)",
        "mode": "yapper",
        "sender": "Alex (Product Yapper)",
        "voice": "Puck",
        "style": "fast, rambling, enthusiastic, slightly chaotic Singaporean tech bro",
        "text": (
            "Eh bro sorry ah, I know I said I'd keep this short, basically I was walking to grab kopi at Tanjong Pagar "
            "and I was thinking about the hackathon deck, right, like maybe we shouldn't use blue, actually blue is okay lah, "
            "anyway long story short, can you help me update the demo video slides before 3pm today and also book the "
            "rehearsal room for 2:30pm? Everything else we can figure out later lah, okay bye!"
        ),
    },
    "ah_ma_clinic": {
        "label": "👵 Ah Ma — Clinic & Panadol (Singlish)",
        "mode": "family_ah_ma",
        "sender": "Ah Ma",
        "voice": "Aoede",
        "style": "gentle, caring elderly Singaporean grandmother speaking Singlish",
        "text": (
            "Hello boy ah, Ah Ma here. Don't disturb you at work lah, just want to remind you this Thursday morning "
            "10am got my polyclinic appointment at Toa Payoh, remember to bring my blue card okay? "
            "Also my Panadol finish already, tonight when you come back can help Ah Ma buy one box? Okay, eat properly ah."
        ),
    },
    "ah_ma_urgent": {
        "label": "🚨 Ah Ma — Urgent Fall Alert",
        "mode": "family_ah_ma",
        "sender": "Ah Ma",
        "voice": "Aoede",
        "style": "shaky, anxious, out-of-breath elderly grandmother asking for help",
        "text": (
            "Ah boy! Quick call me back, I just slipped and fell near the kitchen sink just now. "
            "My hip very painful, I cannot stand up properly. Please call me right now!"
        ),
    },
    "ah_ma_lonely": {
        "label": "💛 Ah Ma — Quiet / Call Nudge",
        "mode": "family_ah_ma",
        "sender": "Ah Ma",
        "voice": "Aoede",
        "style": "soft, slightly wistful, quiet elderly grandmother",
        "text": (
            "Hi dear, nothing important lah. Today raining whole afternoon so I never go downstairs. "
            "The house very quiet today. I know you all very busy with work, it's okay, just wanted to hear your voice."
        ),
    },
}


def add_note(
    source: str,
    sender: str,
    analysis: Dict[str, Any],
    chat_id: Optional[int] = None,
    reply_audio_bytes: Optional[bytes] = None,
    reply_mime: str = "audio/wav",
) -> Dict[str, Any]:
    note_id = uuid.uuid4().hex[:10]
    entry: Dict[str, Any] = {
        "id": note_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,  # "web" | "telegram" | "demo"
        "sender": sender,
        "chat_id": chat_id,
        "analysis": analysis,
        "reply_audio_url": None,
        "reply_audio_b64": None,
        "reply_mime": reply_mime,
    }
    with _lock:
        if reply_audio_bytes:
            _audio_replies[note_id] = (reply_audio_bytes, reply_mime)
            entry["reply_audio_url"] = f"/api/audio/{note_id}"
            entry["reply_audio_b64"] = base64.b64encode(reply_audio_bytes).decode("utf-8")
        _notes.insert(0, entry)
        if len(_notes) > MAX_NOTES:
            removed = _notes.pop()
            _audio_replies.pop(removed["id"], None)
    return entry


def set_reply_audio(note_id: str, audio_bytes: bytes, mime_type: str = "audio/wav") -> Optional[Dict[str, Any]]:
    with _lock:
        _audio_replies[note_id] = (audio_bytes, mime_type)
        for note in _notes:
            if note["id"] == note_id:
                note["reply_audio_url"] = f"/api/audio/{note_id}"
                note["reply_audio_b64"] = base64.b64encode(audio_bytes).decode("utf-8")
                note["reply_mime"] = mime_type
                return note
    return None


def get_audio_reply(note_id: str) -> Optional[tuple[bytes, str]]:
    with _lock:
        return _audio_replies.get(note_id)


def get_note(note_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        for note in _notes:
            if note["id"] == note_id:
                return note
    return None


def list_notes() -> List[Dict[str, Any]]:
    with _lock:
        # Omit large base64 blobs from the polling list; audio streams via /api/audio/{id}
        result = []
        for n in _notes:
            copy = dict(n)
            copy.pop("reply_audio_b64", None)
            result.append(copy)
        return result


def get_cached_sample(sample_id: str) -> Optional[tuple[bytes, str]]:
    with _lock:
        return _sample_clips.get(sample_id)


def cache_sample(sample_id: str, audio_bytes: bytes, mime_type: str) -> None:
    with _lock:
        _sample_clips[sample_id] = (audio_bytes, mime_type)
