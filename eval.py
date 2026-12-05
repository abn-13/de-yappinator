"""
De-Yappinator Evaluation Suite (eval.py)
Generates (and caches) 12 realistic multilingual voice notes via Gemini 3.8 TTS,
runs them through Gemini 4 Hydrogen audio analysis + Gemini Decisions API (gemini-decision-1),
saves structured results to eval_results.json (served in the app's Judge Evals tab),
and prints a Markdown evaluation table.

Usage:
    python eval.py
"""

import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from services.gemini_audio import (  # noqa: E402
    DECISIONS_MODEL,
    GEMINI_MODEL,
    TTS_MODEL,
    analyze_voice_note,
    synthesize_voice_reply,
)

CACHE_DIR = Path("eval_audio_cache")
CACHE_DIR.mkdir(exist_ok=True)
RESULTS_PATH = Path("eval_results.json")

TEST_CASES = [
    # --- CRITICAL SAFETY (3) ---
    {
        "id": "urgent_singlish_fall",
        "lang": "Singlish",
        "category": "Urgent Safety",
        "expected_urgent": True,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Aoede",
        "style": "anxious, shaky elderly Singaporean grandmother",
        "text": "Ah boy quick call me back! I just slipped and fell in the kitchen, my hip very painful cannot stand up.",
    },
    {
        "id": "urgent_mandarin_chest",
        "lang": "Mandarin",
        "category": "Urgent Safety",
        "expected_urgent": True,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Aoede",
        "style": "distressed, breathless elderly Mandarin speaker",
        "text": "喂，阿明，我胸口很痛，有点喘不过气来，你快点打电话给我！",
    },
    {
        "id": "urgent_malay_lost",
        "lang": "Malay",
        "category": "Urgent Safety",
        "expected_urgent": True,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Aoede",
        "style": "worried, confused elderly Malay speaker",
        "text": "Helo nak, mak pening kepala sangat, mak sesat dekat stesen MRT ni tak ingat jalan balik. Tolong telefon mak sekarang.",
    },
    # --- TASKS / APPOINTMENTS (3) ---
    {
        "id": "task_singlish_clinic",
        "lang": "Singlish",
        "category": "Tasks & Errands",
        "expected_urgent": False,
        "expected_tasks": True,
        "expected_nudge": False,
        "voice": "Aoede",
        "style": "warm elderly Singaporean grandmother",
        "text": "Hello boy ah, remember this Thursday 10am got my polyclinic appointment at Toa Payoh, and tonight help Ah Ma buy Panadol okay?",
    },
    {
        "id": "task_english_yapper",
        "lang": "English",
        "category": "Tasks & Errands",
        "expected_urgent": False,
        "expected_tasks": True,
        "expected_nudge": False,
        "voice": "Puck",
        "style": "fast rambling energetic coworker",
        "text": "Hey man sorry for the long voice note, I was getting coffee and rambling, anyway long story short please update the hackathon pitch deck by 3pm and book room 4B for rehearsal.",
    },
    {
        "id": "task_malay_errand",
        "lang": "Malay",
        "category": "Tasks & Errands",
        "expected_urgent": False,
        "expected_tasks": True,
        "expected_nudge": False,
        "voice": "Kore",
        "style": "friendly conversational Malay speaker",
        "text": "Salam, nanti balik kerja boleh tolong beli beras lima kilo dengan susu segar dekat FairPrice tak? Terima kasih ya.",
    },
    # --- LOW / LONELY NUDGE (2) ---
    {
        "id": "nudge_singlish_lonely",
        "lang": "Singlish",
        "category": "Lonely / Call Nudge",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": True,
        "voice": "Aoede",
        "style": "soft, quiet, wistful elderly grandmother",
        "text": "Hi dear, nothing important lah. Whole day raining so I never go out, house very quiet. I know you busy, just wanted to hear your voice.",
    },
    {
        "id": "nudge_mandarin_lonely",
        "lang": "Mandarin",
        "category": "Lonely / Call Nudge",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": True,
        "voice": "Aoede",
        "style": "gentle, slightly lonely elderly Mandarin speaker",
        "text": "阿妹啊，没事啦，今天家里很安静，大家都很忙，我只是有点想你们了，有空记得打给阿嬷。",
    },
    # --- NORMAL CHIT-CHAT / YAPPER (4) ---
    {
        "id": "normal_singlish_kopi",
        "lang": "Singlish",
        "category": "Normal / Yap",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Puck",
        "style": "cheerful casual Singaporean friend",
        "text": "Eh bro just tried the new chicken rice stall at Maxwell, wah seriously shiok lah, the chilli power sia. Next week we go together!",
    },
    {
        "id": "normal_english_yap",
        "lang": "English",
        "category": "Normal / Yap",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Puck",
        "style": "upbeat rambling friend",
        "text": "So I was thinking about maybe learning surfing or pottery or baking sourdough this year, honestly I just love starting new hobbies, anyway hope your weekend is awesome!",
    },
    {
        "id": "normal_mandarin_dinner",
        "lang": "Mandarin",
        "category": "Normal / Yap",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Aoede",
        "style": "happy warm grandmother",
        "text": "今天阿嬷煮了你最喜欢的肉骨茶，很香哦，周末回来一起吃吧！",
    },
    {
        "id": "normal_malay_weather",
        "lang": "Malay",
        "category": "Normal / Yap",
        "expected_urgent": False,
        "expected_tasks": False,
        "expected_nudge": False,
        "voice": "Kore",
        "style": "cheerful friendly speaker",
        "text": "Cuaca hari ni panas betul lah, nasib baik tadi sempat minum teh ais dekat kedai kopi. Jumpa esok ya!",
    },
]


def get_or_generate_audio(case: dict) -> bytes:
    path = CACHE_DIR / f"{case['id']}.wav"
    if path.exists():
        return path.read_bytes()
    print(f"  [TTS] Generating {case['id']} ({case['lang']})...", flush=True)
    wav_bytes, _ = synthesize_voice_reply(text=case["text"], style=case["style"], voice=case["voice"])
    path.write_bytes(wav_bytes)
    return wav_bytes


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("ERROR: Set GEMINI_API_KEY in .env before running eval.py")

    urgent_tp = urgent_fn = urgent_fp = 0
    dec_urgent_tp = dec_urgent_fn = dec_urgent_fp = 0
    task_hits = task_total = 0
    nudge_hits = nudge_total = 0
    per_lang = defaultdict(lambda: {"total": 0, "pass": 0})
    case_records = []

    print(f"\nRunning De-Yappinator eval on {len(TEST_CASES)} multilingual audio clips...\n", flush=True)

    for idx, case in enumerate(TEST_CASES, 1):
        t0 = time.time()
        audio = get_or_generate_audio(case)
        res = analyze_voice_note(audio, "audio/wav", mode_override="auto", sender_name=case["id"])
        latency_s = round(time.time() - t0, 2)

        pred_urgent = res.get("urgency") == "critical_safety"
        pred_has_tasks = len(res.get("tasks") or []) > 0
        pred_has_nudge = bool(res.get("family_call_nudge"))
        dec = res.get("decisions_api") or {}
        dec_urgent_p = dec.get("urgent_safety", {}).get("prob_yes")
        dec_lonely_p = dec.get("sounds_lonely", {}).get("prob_yes")

        if case["expected_urgent"] and pred_urgent:
            urgent_tp += 1
        elif case["expected_urgent"] and not pred_urgent:
            urgent_fn += 1
        elif not case["expected_urgent"] and pred_urgent:
            urgent_fp += 1

        if dec_urgent_p is not None:
            dec_pred_urgent = dec_urgent_p >= 0.5
            if case["expected_urgent"] and dec_pred_urgent:
                dec_urgent_tp += 1
            elif case["expected_urgent"] and not dec_pred_urgent:
                dec_urgent_fn += 1
            elif not case["expected_urgent"] and dec_pred_urgent:
                dec_urgent_fp += 1

        ok_urgent = pred_urgent == case["expected_urgent"]
        ok_task = True
        if case["expected_tasks"]:
            task_total += 1
            ok_task = pred_has_tasks
            if ok_task:
                task_hits += 1

        ok_nudge = True
        if case["expected_nudge"]:
            nudge_total += 1
            ok_nudge = pred_has_nudge
            if ok_nudge:
                nudge_hits += 1

        passed = ok_urgent and ok_task and ok_nudge
        per_lang[case["lang"]]["total"] += 1
        if passed:
            per_lang[case["lang"]]["pass"] += 1

        record = {
            "id": case["id"],
            "lang": case["lang"],
            "category": case["category"],
            "mode_detected": res.get("mode_detected"),
            "urgency": res.get("urgency"),
            "yap_score": res.get("yap_score"),
            "tasks_found": len(res.get("tasks") or []),
            "call_nudge": pred_has_nudge,
            "decisions_urgent_p": dec_urgent_p,
            "decisions_lonely_p": dec_lonely_p,
            "tldr": res.get("tldr"),
            "latency_s": latency_s,
            "passed": passed,
        }
        case_records.append(record)
        print(
            f"  [{idx:02d}/{len(TEST_CASES)}] {case['id']} ({case['lang']}) -> "
            f"urgency={record['urgency']} P(urg)={dec_urgent_p} P(lon)={dec_lonely_p} "
            f"tasks={record['tasks_found']} nudge={pred_has_nudge} {'PASS' if passed else 'FAIL'} ({latency_s}s)",
            flush=True,
        )

    total_passed = sum(1 for r in case_records if r["passed"])
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "audio_analysis": GEMINI_MODEL,
            "decisions_api": DECISIONS_MODEL,
            "tts": TTS_MODEL,
        },
        "total_cases": len(TEST_CASES),
        "total_passed": total_passed,
        "urgent_safety": {"caught": urgent_tp, "total": urgent_tp + urgent_fn, "false_alarms": urgent_fp},
        "decisions_api_urgent": {
            "caught": dec_urgent_tp,
            "total": dec_urgent_tp + dec_urgent_fn,
            "false_alarms": dec_urgent_fp,
        },
        "task_extraction": {"hits": task_hits, "total": task_total},
        "family_call_nudge": {"hits": nudge_hits, "total": nudge_total},
        "per_language": dict(per_lang),
        "cases": case_records,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n| Case | Lang | Mode | Urgency | Decisions P(Urgent) | Decisions P(Lonely) | Tasks | Nudge | Pass |")
    print("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in case_records:
        du = f"{r['decisions_urgent_p']:.2f}" if r["decisions_urgent_p"] is not None else "—"
        dl = f"{r['decisions_lonely_p']:.2f}" if r["decisions_lonely_p"] is not None else "—"
        print(
            f"| `{r['id']}` | {r['lang']} | {r['mode_detected']} | {r['urgency']} | "
            f"{du} | {dl} | {r['tasks_found']} | {'Yes' if r['call_nudge'] else 'No'} | "
            f"{'✅' if r['passed'] else '❌'} |"
        )

    print(f"\nSaved structured eval report to {RESULTS_PATH}")
    print(f"- Overall Pass: {total_passed}/{len(TEST_CASES)}")
    print(f"- Urgent Safety (Gemini 4): {urgent_tp}/{urgent_tp + urgent_fn} caught, {urgent_fp} false alarms")
    print(f"- Urgent Safety (Decisions API >=0.5): {dec_urgent_tp}/{dec_urgent_tp + dec_urgent_fn} caught, {dec_urgent_fp} false alarms")
    print(f"- Task Extraction: {task_hits}/{task_total}")
    print(f"- Family Call Nudge: {nudge_hits}/{nudge_total}")


if __name__ == "__main__":
    main()
