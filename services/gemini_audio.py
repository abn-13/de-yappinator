import base64
import io
import os
import shutil
import subprocess
import tempfile
import wave
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import quote_plus

from google import genai
from pydantic import BaseModel, Field

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
TTS_MODEL = os.environ.get("TTS_MODEL", "gemini-3.8-flash-tts")
DECISIONS_MODEL = os.environ.get("DECISIONS_MODEL", "gemini-decision-1")
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gemini-nano-banana-2.1")

REPLY_PERSONAS: Dict[str, Dict[str, str]] = {
    "warm_grandchild": {
        "label": "👵 Warm Grandchild",
        "short": "GRANDCHILD",
        "voice": "Kore",
        "style": "warm, loving, reassuring Singaporean grandchild speaking gently and naturally",
        "rewrite_instruction": (
            "Write a warm, loving, reassuring 1-2 sentence reply like a caring Singaporean grandchild or family member. "
            "Match the speaker's language (English/Singlish/Mandarin/Malay). Confirm we heard them clearly and reassure them."
        ),
    },
    "savage_roast": {
        "label": "🔥 Savage Roast Host",
        "short": "ROAST HOST",
        "voice": "Puck",
        "style": "witty, playful, deadpan comedy roast host teasing a rambling friend with brisk comedic timing",
        "rewrite_instruction": (
            "Write a sharp, hilarious, playful 1-2 sentence comedy roast teasing them for sending a rambling voice note "
            "(reference their exact topic and yap score!), while still acknowledging the actual request/task. Keep it punchy, fun, and hackathon-stage friendly."
        ),
    },
    "radio_1980s": {
        "label": "📻 1980s Radio Anchor",
        "short": "80S RADIO",
        "voice": "Charon",
        "style": "energetic vintage 1980s FM radio DJ announcer with crisp, punchy, dramatic broadcast delivery",
        "rewrite_instruction": (
            "Write an energetic, dramatic 1-2 sentence 1980s FM radio DJ broadcast sign-off acknowledging their voice note "
            "(e.g. 'Coming to you live on FM 98.7!' + their key task/message). Keep it punchy and hilarious when read aloud."
        ),
    },
    "corporate_polite": {
        "label": "💼 Ultra-Polite Corporate",
        "short": "CORPORATE",
        "voice": "Aoede",
        "style": "hyper-polished, calm, subtly hilarious overly polite corporate executive assistant",
        "rewrite_instruction": (
            "Write a hilariously over-polished, ultra-polite 1-2 sentence corporate executive reply using buzzwords "
            "(e.g. 'circling back', 'per your expansive audio memo', 'aligning on deliverables') while confirming their actual message/tasks."
        ),
    },
}


class TaskItem(BaseModel):
    title: str = Field(description="Short actionable task title.")
    owner: Optional[str] = Field(default=None, description="Who should do this task, if mentioned.")
    due_date: Optional[str] = Field(default=None, description="Human-readable date/time if mentioned, e.g. 'Thursday 10am'.")
    calendar_hint: Optional[str] = Field(
        default=None,
        description="Optional short description for a calendar event.",
    )


class TranscriptSpan(BaseModel):
    text: str = Field(description="Contiguous segment of the spoken transcript.")
    kind: Literal["fluff", "signal", "urgent"] = Field(
        description=(
            "'fluff' for rambling, filler, greetings, apologies, or off-topic tangents; "
            "'signal' for core facts, dates, tasks, or real requests; "
            "'urgent' ONLY for critical safety/medical emergency words (e.g. fell, chest pain, dizzy, lost)."
        )
    )


class VoiceAnalysis(BaseModel):
    mode_detected: Literal["yapper", "family_ah_ma"] = Field(
        description=(
            "Use 'family_ah_ma' if the speaker sounds like an elderly parent/grandparent/family member "
            "sharing health, safety, appointments, errands, or checking in on family. "
            "Otherwise use 'yapper' for friends, coworkers, rambling ideas, or general voice notes."
        )
    )
    language_detected: str = Field(
        description="Primary language or mix detected, e.g. 'Singlish', 'English', 'Mandarin', 'Malay', 'Mixed English/Mandarin'."
    )
    transcript: str = Field(
        description="Faithful transcript of the audio, preserving Singlish particles (lah, leh, lor, sia) or Mandarin/Malay words naturally."
    )
    transcript_spans: List[TranscriptSpan] = Field(
        default_factory=list,
        description=(
            "Break the full transcript into 3 to 10 sequential spans that reconstruct the transcript, "
            "tagging each span as 'fluff', 'signal', or 'urgent' so the UI can visually strike out fluff and highlight signal."
        ),
    )
    tldr: str = Field(
        description="One ultra-crisp sentence capturing only the real point of the voice note."
    )
    briefing_script: str = Field(
        description=(
            "An ultra-fast 5-second spoken audio summary (max 14 words) that compresses the entire voice note "
            "into one punchy spoken line, e.g. 'Alex wants the pitch deck by 3pm and Room 4B booked at 2:30.'"
        )
    )
    yap_score: int = Field(
        ge=0,
        le=100,
        description="0 to 100 percentage of fluff/rambling/filler vs. actual signal. 0 = pure signal, 100 = pure yap.",
    )
    yap_verdict: str = Field(
        description=(
            "In 'yapper' mode: a short, playful, witty 1-line roast or verdict on their yapping. "
            "In 'family_ah_ma' mode: a warm, respectful 1-line summary of how she/they sounded."
        )
    )
    sticker_title: str = Field(
        description=(
            "A punchy 2-to-4 word uppercase award title for their printed receipt & Nano Banana trophy badge, "
            "e.g. 'CERTIFIED KOPITIAM YAPPER', 'PURE SIGNAL PRO', 'AH MA PRIORITY ALERT', 'WARM FAMILY CHECK-IN'."
        )
    )
    urgency: Literal["normal", "high", "critical_safety"] = Field(
        description=(
            "'critical_safety' ONLY for real safety/medical emergencies like a fall, chest pain, severe dizziness, "
            "getting lost, fire, or urgent help needed now. 'high' for time-sensitive errands/appointments today. "
            "'normal' for everything else."
        )
    )
    urgency_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0) in the urgency classification.",
    )
    safety_alert: Optional[str] = Field(
        default=None,
        description=(
            "Populated ONLY when urgency is 'critical_safety'. Clear alert for family to call immediately "
            "(and mention calling 995 in Singapore if serious). NEVER give medical advice or diagnosis."
        ),
    )
    tone: str = Field(
        description="Short vocal tone label, e.g. 'cheerful', 'rambling', 'rushed', 'warm', 'low_or_lonely', 'distressed'."
    )
    family_call_nudge: Optional[str] = Field(
        default=None,
        description=(
            "Populated ONLY in 'family_ah_ma' mode if the speaker sounds lonely, quiet, or down. "
            "A gentle private nudge to family (e.g. 'Ah Ma sounded a bit quiet today — maybe give her a call tonight.'). "
            "NEVER give therapy or speak to the speaker about mental health."
        ),
    )
    tasks: List[TaskItem] = Field(
        default_factory=list,
        description="Concrete action items, errands, or appointments extracted from the voice note.",
    )
    suggested_reply_text: str = Field(
        description=(
            "A short (1-2 sentence), warm, natural spoken reply in the speaker's language. "
            "In 'family_ah_ma' mode, reassure them lovingly that the family heard them. "
            "In 'yapper' mode, give a crisp, friendly or playfully concise acknowledgement."
        )
    )
    reply_voice_style: str = Field(
        description="Short speaking style instruction for TTS, e.g. 'warm, reassuring, friendly Singaporean family tone' or 'upbeat, playful, concise'."
    )


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return key


def estimate_audio_duration(audio_bytes: bytes, mime_type: str = "audio/wav") -> float:
    """Measure exact audio duration in seconds via wave header or ffprobe."""
    if mime_type == "audio/wav":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                if rate > 0:
                    return round(frames / float(rate), 1)
        except Exception:
            pass
    if shutil.which("ffprobe"):
        try:
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as tmp:
                tmp.write(audio_bytes)
                tmp.flush()
                out = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        tmp.name,
                    ],
                    stderr=subprocess.DEVNULL,
                )
                return round(float(out.decode().strip()), 1)
        except Exception:
            pass
    # Conservative byte-rate fallback
    return round(max(3.0, len(audio_bytes) / 16000.0), 1)


def normalize_mime_type(mime_type: Optional[str], filename: str = "") -> str:
    """Normalize browser/Telegram MIME types to Gemini-supported audio MIME types."""
    mt = (mime_type or "").split(";")[0].strip().lower()
    mapping = {
        "audio/oga": "audio/ogg",
        "audio/opus": "audio/ogg",
        "application/ogg": "audio/ogg",
        "audio/x-wav": "audio/wav",
        "audio/wave": "audio/wav",
        "audio/mpeg": "audio/mp3",
        "audio/x-m4a": "audio/mp4",
        "audio/m4a": "audio/mp4",
        "video/webm": "audio/webm",
    }
    if mt in mapping:
        return mapping[mt]
    if mt.startswith("audio/"):
        return mt
    ext = os.path.splitext(filename.lower())[1]
    ext_map = {
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".wav": "audio/wav",
        ".mp3": "audio/mp3",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
    }
    return ext_map.get(ext, "audio/ogg")


def convert_to_wav_if_needed(audio_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """Convert WebM/Opus or tricky formats to clean WAV via ffmpeg if available."""
    if mime_type in {"audio/wav", "audio/mp3", "audio/ogg", "audio/flac", "audio/aac", "audio/mp4"}:
        return audio_bytes, mime_type
    if not shutil.which("ffmpeg"):
        return audio_bytes, mime_type
    try:
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as src, tempfile.NamedTemporaryFile(
            suffix=".wav", delete=True
        ) as dst:
            src.write(audio_bytes)
            src.flush()
            subprocess.run(
                ["ffmpeg", "-y", "-i", src.name, "-ac", "1", "-ar", "16000", dst.name],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return dst.read(), "audio/wav"
    except Exception:
        return audio_bytes, mime_type


def wav_to_ogg_opus(wav_bytes: bytes) -> Optional[bytes]:
    """Convert WAV to OGG/Opus so Telegram sendVoice renders a native voice waveform."""
    if not shutil.which("ffmpeg"):
        return None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as src, tempfile.NamedTemporaryFile(
            suffix=".ogg", delete=True
        ) as dst:
            src.write(wav_bytes)
            src.flush()
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    src.name,
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "32k",
                    "-vbr",
                    "on",
                    dst.name,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return dst.read()
    except Exception:
        return None


def build_calendar_url(task: TaskItem) -> str:
    """Create a 1-tap Google Calendar event URL (no OAuth required)."""
    title = quote_plus(task.title)
    details_parts = []
    if task.owner:
        details_parts.append(f"Owner: {task.owner}")
    if task.due_date:
        details_parts.append(f"When: {task.due_date}")
    if task.calendar_hint:
        details_parts.append(task.calendar_hint)
    details = quote_plus(" | ".join(details_parts) or "Added via De-Yappinator")
    return f"https://calendar.google.com/calendar/render?action=TEMPLATE&text={title}&details={details}"


def probe_decisions_api(audio_bytes: bytes, mime_type: str) -> Optional[Dict[str, Any]]:
    """Calibrated yes/no check via Gemini Decisions API (gemini-decision-1, v1beta)."""
    if os.environ.get("ENABLE_DECISIONS_API", "true").lower() not in {"1", "true", "yes"}:
        return None
    try:
        client = genai.Client(api_key=_get_api_key(), http_options={"api_version": "v1beta"})
        encoded = base64.b64encode(audio_bytes).decode("utf-8")
        result = client.decisions.create(
            model=DECISIONS_MODEL,
            input=[
                {
                    "type": "audio",
                    "data": encoded,
                    "mime_type": mime_type,
                }
            ],
            questions={
                "urgent_safety": {
                    "type": "noul",
                    "instructions": (
                        "Does the speaker report an urgent physical safety or medical emergency "
                        "(e.g. a fall, chest pain, severe dizziness, being lost, or needing immediate help)?"
                    ),
                },
                "sounds_lonely": {
                    "type": "noul",
                    "instructions": "Does the speaker sound lonely, sad, or hoping someone will call or visit them?",
                },
            },
        )
        answers = {}
        for k in ("urgent_safety", "sounds_lonely"):
            ans = result.answers.get(k) if hasattr(result, "answers") and result.answers else None
            if ans is not None:
                answers[k] = {
                    "prob_yes": round(float(getattr(ans, "noul", 0.0)), 3),
                    "confidence": round(float(getattr(ans, "confidence", 0.0)), 3),
                }
        return answers or None
    except Exception:
        return None


def analyze_voice_note(
    audio_bytes: bytes,
    mime_type: str,
    mode_override: str = "auto",
    sender_name: str = "Speaker",
) -> Dict[str, Any]:
    """Analyze a voice note using Gemini 4 Hydrogen native audio + structured JSON."""
    clean_mime = normalize_mime_type(mime_type)
    audio_bytes, clean_mime = convert_to_wav_if_needed(audio_bytes, clean_mime)
    orig_duration = estimate_audio_duration(audio_bytes, clean_mime)

    mode_instruction = ""
    if mode_override == "family_ah_ma":
        mode_instruction = "Force mode_detected to 'family_ah_ma' and treat this as a family/elderly parent voice note."
    elif mode_override == "yapper":
        mode_instruction = "Force mode_detected to 'yapper' and give a playful, witty Yap Score and roast verdict."
    else:
        mode_instruction = (
            "Auto-detect mode_detected: use 'family_ah_ma' if it sounds like an elderly parent/grandparent/family member "
            "talking about health, falls, clinic, medicine, groceries, or missing family; otherwise use 'yapper'."
        )

    prompt = (
        f"You are De-Yappinator, a Singapore-aware AI voice note intelligence console built with Gemini 4.\n"
        f"Listen carefully to BOTH the words and vocal tone of this voice note from '{sender_name}'.\n"
        f"It may be in English, Singlish, Mandarin, Malay, or a natural mix.\n"
        f"{mode_instruction}\n\n"
        "Rules:\n"
        "1. Be accurate on Singlish/Singapore context (e.g. polyclinic, Panadol, kopitiam, MRT, 995, lah/leh/lor/sia).\n"
        "2. Populate transcript_spans by splitting the transcript sequentially into 'fluff' (rambling, tangents, filler), "
        "'signal' (the real core point/dates/tasks), and 'urgent' (only real safety emergencies).\n"
        "3. Write briefing_script as a crisp 5-second spoken briefing (max 14 words) that summarizes the entire note fast.\n"
        "4. Set urgency='critical_safety' ONLY for real safety emergencies (fall, chest pain, severe dizziness, lost, fire). "
        "NEVER give medical advice or diagnose; tell family to call now or call 995 if serious.\n"
        "5. In 'family_ah_ma' mode, if the speaker sounds quiet/low/lonely, populate family_call_nudge for the family ONLY. "
        "NEVER offer therapy or mental health counseling.\n"
        "6. Extract concrete tasks/errands/appointments with owner and due_date whenever mentioned.\n"
        "7. Keep suggested_reply_text concise (1-2 sentences) and warm so it sounds natural when spoken via TTS."
    )

    client = genai.Client(api_key=_get_api_key())
    encoded = base64.b64encode(audio_bytes).decode("utf-8")

    interaction = client.interactions.create(
        model=GEMINI_MODEL,
        input=[
            {"type": "text", "text": prompt},
            {
                "type": "audio",
                "data": encoded,
                "mime_type": clean_mime,
            },
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": VoiceAnalysis.model_json_schema(),
        },
        store=False,
    )

    parsed = VoiceAnalysis.model_validate_json(interaction.output_text)
    data = parsed.model_dump()
    for idx, task in enumerate(parsed.tasks):
        data["tasks"][idx]["calendar_url"] = build_calendar_url(task)

    # Calibrated Decisions API check
    decisions = probe_decisions_api(audio_bytes, clean_mime)
    if decisions:
        data["decisions_api"] = decisions

    data["original_duration_s"] = orig_duration
    data["model_used"] = GEMINI_MODEL
    return data


def convert_to_browser_wav(audio_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """Ensure original audio is playable in every browser (Chrome + Safari) via WAV conversion if needed."""
    if mime_type in {"audio/wav", "audio/mp3", "audio/mp4"}:
        return audio_bytes, mime_type
    if not shutil.which("ffmpeg"):
        return audio_bytes, mime_type
    try:
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as src, tempfile.NamedTemporaryFile(
            suffix=".wav", delete=True
        ) as dst:
            src.write(audio_bytes)
            src.flush()
            subprocess.run(
                ["ffmpeg", "-y", "-i", src.name, "-ac", "1", "-ar", "16000", dst.name],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return dst.read(), "audio/wav"
    except Exception:
        return audio_bytes, mime_type


def rewrite_reply_for_persona(
    sender: str,
    analysis: Dict[str, Any],
    persona_key: str,
) -> str:
    """Use Gemini 4 Hydrogen to genuinely rewrite the reply script in the chosen persona's voice."""
    p_cfg = REPLY_PERSONAS.get(persona_key) or REPLY_PERSONAS["warm_grandchild"]
    tasks_str = ", ".join(t.get("title", "") for t in (analysis.get("tasks") or [])) or "none"
    prompt = (
        f"You are writing a short spoken voice-note reply to {sender}.\n"
        f"Context from their voice note:\n"
        f"- Language: {analysis.get('language_detected', 'English')}\n"
        f"- Mode: {analysis.get('mode_detected', 'yapper')}\n"
        f"- Yap Score: {analysis.get('yap_score', 50)}%\n"
        f"- TL;DR: {analysis.get('tldr', '')}\n"
        f"- Tasks: {tasks_str}\n"
        f"- Transcript snippet: {(analysis.get('transcript') or '')[:300]}\n\n"
        f"Persona instructions: {p_cfg['rewrite_instruction']}\n"
        f"Return ONLY the exact spoken reply text (1-2 crisp sentences, max 30 words). No quotes, no markdown, no stage directions."
    )
    client = genai.Client(api_key=_get_api_key())
    interaction = client.interactions.create(
        model=GEMINI_MODEL,
        input=prompt,
        store=False,
    )
    text = (interaction.output_text or "").strip().strip('"').strip("'")
    return text or analysis.get("suggested_reply_text") or "Got your voice note!"


def synthesize_voice_reply(
    text: str,
    style: str = "warm, friendly, natural conversational tone",
    voice: str = "Kore",
) -> tuple[bytes, str]:
    """Generate expressive spoken audio using Gemini 3.8 Flash TTS."""
    client = genai.Client(api_key=_get_api_key(), http_options={"api_version": "v1beta"})
    interaction = client.interactions.create(
        model=TTS_MODEL,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {"voice": voice},
            ]
        },
        store=False,
    )

    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError("TTS model did not return audio output.")

    wav_bytes = base64.b64decode(interaction.output_audio.data)
    mime_type = getattr(interaction.output_audio, "mime_type", None) or "audio/wav"
    return wav_bytes, mime_type


def generate_yapper_sticker(
    sender: str,
    mode: str,
    yap_score: int,
    sticker_title: str,
    tldr: str,
) -> tuple[bytes, str]:
    """Generate a custom die-cut trophy badge sticker using Gemini Nano Banana 2.1."""
    client = genai.Client(api_key=_get_api_key())
    if mode == "family_ah_ma":
        theme_desc = (
            "a heartwarming retro Singaporean family care enamel pin badge with a cute golden kettle/heart "
            "and soundwave icon in warm cream, emerald green, and signal orange"
        )
    elif yap_score >= 65:
        theme_desc = (
            "a hilarious Teenage-Engineering-style retro risograph die-cut trophy sticker showing an overheating "
            "vintage cassette megaphone shooting colorful soundwaves and kopi cups, in warm cream, matte black, and bright signal orange"
        )
    else:
        theme_desc = (
            "a sleek Teenage-Engineering-style retro industrial design die-cut badge showing a precision analog VU needle "
            "and sparkling audio crystal in warm cream, cobalt blue, and signal orange"
        )

    prompt = (
        f"Design {theme_desc}. "
        f"Minimal bold Swiss geometric graphic style, thick crisp white die-cut sticker border on a warm stone-cream (#F4F1EA) background, "
        f"clean flat vector print texture, include ONLY the crisp bold graphic label '{sticker_title}' and '{yap_score}%' integrated cleanly into the badge design. "
        f"No paragraphs, no tiny unreadable text, centered square composition."
    )

    interaction = client.interactions.create(
        model=IMAGE_MODEL,
        input=prompt,
        response_format={"type": "image"},
        store=False,
    )

    if not interaction.output_image or not interaction.output_image.data:
        raise RuntimeError("Nano Banana 2.1 did not return image output.")

    img_bytes = base64.b64decode(interaction.output_image.data)
    mime_type = getattr(interaction.output_image, "mime_type", None) or "image/png"
    return img_bytes, mime_type
