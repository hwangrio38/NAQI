"""NAQI: تحويل تسجيل المحاضرة إلى مقاطع منظّمة وملخّصة."""
import base64
import html
import json
import math
import os
import tempfile
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import streamlit as st

# ---------------- إعدادات التطبيق ----------------
MODEL = os.environ.get("NAQI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.environ.get("NAQI_FALLBACK_MODEL", "gemini-3.6-flash")
FALLBACK_MODEL_2 = os.environ.get("NAQI_FALLBACK_MODEL_2", "gemini-2.5-flash")
MODELS = [m for i, m in enumerate([MODEL, FALLBACK_MODEL, FALLBACK_MODEL_2]) if m and m not in [MODEL, FALLBACK_MODEL, FALLBACK_MODEL_2][:i]]
MAX_MB = 25
MAX_MINUTES = 60
MAX_RETRIES = 7
TIMEOUT_MS = 150_000      # مهلة كل طلب إلى Gemini (بالملي ثانية) حتى لا يعلق للأبد
JOB_DEADLINE_S = 480     # أقصى زمن كلي للمعالجة قبل إظهار الخطأ
JOB_TTL_S = 2 * 3600     # مدة بقاء النتيجة في ذاكرة الخادم
MAX_JOBS = 6
INLINE_LIMIT_MB = 18     # أقل من هذا الحجم يُرسل مباشرة بلا خطوة رفع منفصلة (أسرع)
MIME = {
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac",
}
FORMATS_TEXT = "MP3 · WAV · M4A · AAC · OGG · OPUS · FLAC"

PROMPT = """
ROLE: You are a teaching assistant for Arabic-speaking university students.
CONTEXT: The audio is a university lecture recorded by a student. The lecturer speaks
an Arabic dialect, often mixed with English terms. Subject: "{subject}".
Audio length: {length}.
TASK: Split the lecture into topic segments. For each segment decide if it is
RELEVANT to the subject (explanation, definition, example, exam hint, assignment)
or SIDE-TALK (jokes, attendance, small talk, unrelated stories, logistics noise).
Then write a short Arabic summary only for relevant segments.
CONSTRAINTS:
{tx_rule}
- Aim for segments of roughly 2 to 8 minutes, at most 12 segments.
- Use only what is said in the audio. Never invent facts.
- Times are integer seconds from the start of the audio. start < end.
- Summary: ONE short Arabic sentence (max 25 words), plain Modern Standard Arabic.
- If you are unsure, set "relevant" to true and lower "confidence".
- Keep English technical terms in English letters (e.g. Machine Learning).
- If the audio is noisy, still do your best and lower "confidence". Never refuse.
- Also list questions asked to the class (max 10) with their time, each under 20 words.
FORMAT: return ONLY valid JSON, no extra text:
{example}
"""

TX_RULE_ON = (
    '- For every RELEVANT segment add "transcript": the words spoken in that segment, written as spoken '
    "(keep the lecturer's dialect wording, English terms in English letters), without filler sounds, "
    'split into short paragraphs with \\n. Use "" for side-talk segments.'
)
TX_RULE_OFF = "- Do NOT transcribe the lecture. Return only segments, short summaries and questions."
EXAMPLE_ON = (
    '{"segments": [{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "summary": "...", "transcript": "..."}],\n'
    ' "questions": [{"time": 120, "text": "..."}]}'
)
EXAMPLE_OFF = (
    '{"segments": [{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "summary": "..."}],\n'
    ' "questions": [{"time": 120, "text": "..."}]}'
)


# ---------------- أدوات مساعدة ----------------
def fmt(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def get_audio_duration(audio_bytes, filename):
    """قراءة مدة الملف الصوتي بواسطة Mutagen."""
    from mutagen import File as MutagenFile

    suffix = Path(filename).suffix.lower() or ".mp3"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(audio_bytes)
            temp_path = temp.name
        media = MutagenFile(temp_path)
        if media is None or not getattr(media, "info", None):
            raise ValueError("تعذّر قراءة مدة الملف الصوتي.")
        duration = getattr(media.info, "length", None)
        if duration is None or duration <= 0:
            raise ValueError("لم نتمكن من تحديد مدة التسجيل.")
        return float(duration)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def validate(data, max_seconds):
    """طبقة التحقق بقواعد ثابتة: ترفض البنية الخاطئة وتنظّف القيم الشاذة."""
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("لم يُرجع النموذج قائمة مقاطع صالحة.")

    clean = []
    for seg in data["segments"]:
        try:
            start = int(seg["start"])
            end = int(seg["end"])
            relevant = seg["relevant"]
            if not isinstance(relevant, bool):
                continue
            confidence = float(seg.get("confidence", 0.5))
            summary = str(seg.get("summary", "")).strip()
            transcript = str(seg.get("transcript", "") or "").strip()
        except (KeyError, TypeError, ValueError, AttributeError):
            continue

        if start < 0 or start >= max_seconds or end <= start:
            continue
        end = min(end, int(max_seconds))  # قصّ النهاية بدل حذف المقطع
        if relevant and not summary:
            continue
        clean.append({
            "start": start,
            "end": end,
            "relevant": relevant,
            "confidence": min(max(confidence, 0.0), 1.0),
            "summary": summary,
            "transcript": transcript,
        })

    if not clean:
        raise ValueError("لم يتم العثور على مقاطع صالحة في نتيجة التحليل.")

    questions = []
    raw_questions = data.get("questions", [])
    if isinstance(raw_questions, list):
        for q in raw_questions:
            try:
                stamp = int(q["time"])
                question = str(q["text"]).strip()
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= stamp <= max_seconds and question:
                questions.append({"time": stamp, "text": question})

    return sorted(clean, key=lambda x: x["start"]), sorted(
        questions, key=lambda x: x["time"]
    )


def parse_json(text):
    """يستخلص أول كائن JSON من الرد حتى لو أحاطته علامات ```json أو نص زائد."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    if start < 0:
        raise ValueError("الرد لا يحتوي على JSON.")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def is_temporary_api_error(error):
    message = str(error).lower()
    return any(code in message for code in (
        "429", "500", "502", "503", "504",
        "resource_exhausted", "unavailable", "internal",
        "deadline_exceeded", "timeout", "timed out", "temporarily",
    ))


def make_config(low_thinking):
    from google.genai import types

    kwargs = {"response_mime_type": "application/json"}
    if low_thinking:
        # أقل مستوى «تفكير» داخلي يختصر زمن الاستجابة في هذه المهمة.
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        except Exception:
            pass
    return types.GenerateContentConfig(**kwargs)


def build_audio_part(client, audio_bytes, suffix):
    from google.genai import types

    """الملفات الصغيرة تُرسل مباشرة (أسرع). الكبيرة تُرفع عبر Files API وننتظر جاهزيتها."""
    mime = MIME.get(suffix, "audio/mpeg")
    if len(audio_bytes) <= INLINE_LIMIT_MB * 1024 * 1024:
        return types.Part.from_bytes(data=audio_bytes, mime_type=mime), None

    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            path = tmp.name
        uploaded = client.files.upload(file=path, config={"mime_type": mime})
        for _ in range(60):
            if "PROCESSING" not in str(getattr(uploaded, "state", "")):
                break
            time.sleep(1)
            uploaded = client.files.get(name=uploaded.name)
        return uploaded, uploaded
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def estimate_seconds(duration, with_tx=True):
    """تقدير زمن التحليل (يُستخدم للنسبة المئوية ولتوقيت إرسال نموذج احتياطي)."""
    base = 15 + (duration or 300) * 0.06
    if with_tx:
        base *= 1.8
    return min(300.0, max(20.0, base))


def compress_audio(audio_bytes, suffix, log):
    """يضغط الصوت إلى أحادي 16kHz بجودة كافية للكلام: يصغر الملف 5-10 أضعاف فيُرسل أسرع.
    لا يؤثر على التوقيتات، وإن لم تتوفر أداة الضغط يُستخدم الملف الأصلي."""
    if len(audio_bytes) < 2 * 1024 * 1024:
        return audio_bytes, suffix
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    if not exe:
        log("ffmpeg غير متوفر: أُرسل الملف الأصلي")
        return audio_bytes, suffix
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in" + suffix)
            dst = os.path.join(tmp, "out.mp3")
            with open(src, "wb") as f:
                f.write(audio_bytes)
            subprocess.run(
                [exe, "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", dst],
                check=True, timeout=150, capture_output=True,
            )
            with open(dst, "rb") as f:
                out = f.read()
        if 0 < len(out) < len(audio_bytes):
            log(f"ضُغط الملف من {len(audio_bytes) / 1048576:.1f} إلى {len(out) / 1048576:.1f} MB")
            return out, ".mp3"
    except Exception as error:
        log(f"تعذّر الضغط: {str(error)[:120]}")
    return audio_bytes, suffix


def process(client, audio_bytes, suffix, subject, duration=None,
            stage_callback=None, log_callback=None, with_tx=True):
    """يحلل التسجيل. يعيد {"status": "ok", ...} أو {"status": "error", ...}."""
    uploaded = None

    def stage(name):
        if stage_callback:
            stage_callback(name)

    def log(message):
        if log_callback:
            log_callback(message)

    try:
        stage("preparing")
        audio_bytes, suffix = compress_audio(audio_bytes, suffix, log)
        audio_part, uploaded = build_audio_part(client, audio_bytes, suffix)

        stage("analyzing")
        length = f"{int(duration)} seconds" if duration else "unknown"
        prompt = PROMPT.format(
            subject=subject.strip() or "unspecified", length=length,
            tx_rule=TX_RULE_ON if with_tx else TX_RULE_OFF,
            example=EXAMPLE_ON if with_tx else EXAMPLE_OFF,
        )
        hedge_s = min(120.0, max(25.0, estimate_seconds(duration, with_tx) * 0.8))
        max_seconds = (duration if duration else MAX_MINUTES * 60) + 5

        from google.genai import types

        low_thinking = hasattr(types, "ThinkingConfig")

        def attempt(model):
            think = low_thinking
            while True:
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=[prompt, audio_part],
                        config=make_config(think),
                    )
                    text = response.text
                    if not text:
                        try:
                            reason = response.candidates[0].finish_reason
                        except Exception:
                            reason = "unknown"
                        raise ValueError(f"رد فارغ من النموذج (finish_reason={reason})")
                    return validate(parse_json(text), max_seconds)
                except Exception as error:
                    if think and "thinking" in str(error).lower():
                        think = False  # النموذج لا يدعم الإعداد: أعد المحاولة بدونه
                        continue
                    raise

        last_error = ""
        started = time.time()
        launched = 0
        pending = {}
        pool = ThreadPoolExecutor(max_workers=len(MODELS))

        def launch():
            nonlocal launched
            model = MODELS[launched % len(MODELS)]
            launched += 1
            pending[pool.submit(attempt, model)] = model
            log(f"إرسال الطلب إلى {model}")

        launch()
        try:
            while True:
                finished, _ = wait(list(pending), timeout=hedge_s, return_when=FIRST_COMPLETED)
                for fut in finished:
                    model = pending.pop(fut)
                    try:
                        segments, questions = fut.result()
                        stage("complete")
                        return {"status": "ok", "segments": segments, "questions": questions}
                    except Exception as error:
                        last_error = str(error)
                        log(f"{model}: {last_error[:160]}")
                if time.time() - started > JOB_DEADLINE_S:
                    break
                can_launch = launched <= MAX_RETRIES and len(pending) < len(MODELS)
                if not finished and can_launch:
                    launch()  # الرد تأخر: جرّب نموذجاً ثانياً بالتوازي وخذ الأسرع
                elif finished and not pending:
                    if launched > MAX_RETRIES:
                        break
                    if is_temporary_api_error(last_error):
                        time.sleep(1.5)
                    launch()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return {
            "status": "error",
            "message": "تعذّرت معالجة التسجيل حالياً. يرجى المحاولة بعد قليل.",
            "detail": last_error,
        }
    except Exception as error:
        return {
            "status": "error",
            "message": "تعذّر تجهيز الملف أو الاتصال بخدمة التحليل.",
            "detail": str(error),
        }
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


# ---------------- المهام الخلفية (تبقى بعد تحديث الصفحة) ----------------
def run_job(job, client):
    """تعمل في خيط خلفي: لا تستخدم st هنا أبداً."""
    try:
        result = process(
            client, job["audio"], job["suffix"], job["subject"], job["duration"],
            with_tx=job.get("with_tx", True), stage_callback=lambda s: job.update(stage=s),
            log_callback=lambda m: job["log"].append(m),
        )
    except Exception as error:
        result = {"status": "error", "message": "حدث خطأ غير متوقع.", "detail": str(error)}
    result["subject"] = job["subject"]
    job["result"] = result
    job["status"] = "done" if result["status"] == "ok" else "error"
    job["finished"] = time.time()


def purge_jobs(jobs):
    now = time.time()
    for jid in [j for j, v in jobs.items() if now - v["created"] > JOB_TTL_S]:
        jobs.pop(jid, None)
    while len(jobs) >= MAX_JOBS:
        jobs.pop(min(jobs, key=lambda j: jobs[j]["created"]), None)


def start_job(jobs, client, audio_bytes, name, suffix, subject, duration, with_tx=True):
    purge_jobs(jobs)
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "name": name, "suffix": suffix, "subject": subject.strip(),
        "duration": duration, "audio": audio_bytes, "with_tx": with_tx,
        "mime": MIME.get(suffix, "audio/mpeg"),
        "status": "running", "stage": "preparing", "log": [],
        "created": time.time(), "result": None,
    }
    jobs[job_id] = job
    threading.Thread(target=run_job, args=(job, client), daemon=True).start()
    return job_id


# ---------------- عناصر التصميم (واجهة داكنة نيون) ----------------
LETTERS = {
    "N": [[(0, 7)], [(0, 2.3)], [(2.4, 4.6)], [(4.7, 7)], [(0, 7)]],
    "A": [[(4.5, 7)], [(2, 4.3), (4.8, 5.6)], [(0, 1.9), (4.8, 5.6)], [(2, 4.3), (4.8, 5.6)], [(4.5, 7)]],
    "Q": [[(1.8, 5.2)], [(0, 1.7), (5.3, 7)], [(0, 1.7), (5.3, 7)], [(0, 1.7), (5.3, 7)], [(1.8, 5.2)], [(6, 7.4)]],
    "I": [[(0, 1.3), (5.7, 7)], [(0, 7)], [(0, 1.3), (5.7, 7)]],
}


def letter_svg(ch):
    """حرف مرسوم بأعمدة صوتية (مثل موجة تسجيل)."""
    cols = LETTERS[ch]
    bars = ""
    for i, segs in enumerate(cols):
        for r1, r2 in segs:
            bars += (
                f'<rect class="eq" style="animation-delay:{i * 0.15:.2f}s" x="{i * 11 + 1}" '
                f'y="{r1 * 10}" width="9" height="{(r2 - r1) * 10:g}" rx="4.5" fill="url(#lb)"/>'
            )
    return (
        f'<svg class="lt" viewBox="0 0 {len(cols) * 11 + 1} 74" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="lb" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4f73b8"/>'
        f'<stop offset="1" stop-color="#2f4a82"/></linearGradient></defs>{bars}</svg>'
    )



def wave_svg(side, n=14):
    """موجة صوتية تتلاشى نحو الطرف، تحيط بالاسم فيبدو كمقطع تسجيل."""
    bars = ""
    for i in range(n):
        k = i / (n - 1)  # 0 عند الحرف، 1 عند الطرف
        h = max(8, 54 * (1 - k) ** 0.8 * (0.55 + 0.45 * abs(math.sin(i * 1.7 + (2 if side else 0)))))
        x = (n - 1 - i) * 9 if side == "l" else i * 9
        bars += (f'<rect class="eq" style="animation-delay:{i * 0.1:.2f}s" x="{x + 1}" y="{37 - h / 2:.1f}" '
                 f'width="5" height="{h:.1f}" rx="2.5" fill="#7d9fe0" fill-opacity="{0.95 - k * 0.6:.2f}"/>')
    return (f'<svg class="wv" viewBox="0 0 {n * 9 + 1} 74" preserveAspectRatio="none" '
            f'xmlns="http://www.w3.org/2000/svg">{bars}</svg>')


def _bg_lines():
    """خطوط موجية رفيعة تخرج من جانبي الصفحة كما في التصميم المرجعي."""
    out = ""
    for side in (0, 1):
        for i in range(13):
            y0 = 236 + i * 9
            pts = []
            for x in range(0, 421, 14):
                xx = x if side == 0 else 580 + x
                fade = (x / 420) if side == 0 else (1 - x / 420)
                amp = (10 + 26 * abs(math.sin(i * 0.45 + 0.6))) * (0.25 + 0.75 * (1 - fade))
                y = y0 + amp * math.sin(x / 52 + i * 0.32 + side * 1.7)
                pts.append(f"{xx},{y:.1f}")
            out += f"<polyline points='{' '.join(pts)}' fill='none' stroke='%235b7bff' stroke-width='1' stroke-opacity='.55'/>"
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1000 520' preserveAspectRatio='none'>{out}</svg>"


BG_LINES = _bg_lines()

# سحابة الرفع: سحابة زجاجية + سهم متدرج + موجتان صوتيتان
def _cloud_icon():
    left = "".join(
        f'<rect class="eq" style="animation-delay:{i * .1:.1f}s" x="{26 + i * 6}" y="{98 - h / 2:g}" width="3" height="{h}" rx="1.5" fill="#46d3ff"/>'
        for i, h in enumerate([8, 18, 30, 20, 12, 7])
    )
    right = "".join(
        f'<rect class="eq" style="animation-delay:{i * .1:.1f}s" x="{98 + i * 6}" y="{98 - h / 2:g}" width="3" height="{h}" rx="1.5" fill="#5dffb4"/>'
        for i, h in enumerate([7, 12, 20, 30, 18, 8])
    )
    return (
        '<svg viewBox="0 0 160 124" width="150" height="116" xmlns="http://www.w3.org/2000/svg"><defs>'
        '<linearGradient id="cf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8fa8ff" stop-opacity=".55"/>'
        '<stop offset="1" stop-color="#3b3fb0" stop-opacity=".35"/></linearGradient>'
        '<linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3fd0ff"/>'
        '<stop offset="1" stop-color="#5dffb4"/></linearGradient></defs>'
        '<path d="M42 82C20 82 12 62 24 50C26 36 42 30 52 38C56 18 82 10 98 24C108 12 130 18 132 40C150 44 152 74 130 82Z" '
        'fill="url(#cf)" stroke="#6fd6ff" stroke-width="2.4" stroke-linejoin="round"/>'
        '<path d="M34 50C40 40 50 38 56 42" fill="none" stroke="#fff" stroke-opacity=".5" stroke-width="2" stroke-linecap="round"/>'
        f'<path d="M80 30L60 56H74V100H86V56H100Z" fill="url(#ar)"/>{left}{right}</svg>'
    )


CLOUD_ICON = _cloud_icon()

NOTE_ICON = (
    '<svg viewBox="0 0 24 24" width="20" height="20"><defs><linearGradient id="mg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#58d6ff"/><stop offset="1" stop-color="#b17cff"/></linearGradient></defs>'
    '<path d="M9 18V5l11-2v13" fill="none" stroke="url(#mg)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="6.5" cy="18" r="3" fill="url(#mg)"/><circle cx="17.5" cy="16" r="3" fill="url(#mg)"/></svg>'
)
BARS_ICON = (
    '<svg viewBox="0 0 24 24" width="20" height="20"><rect x="3" y="12" width="4.5" height="9" rx="1.5" fill="#40e0c0"/>'
    '<rect x="9.5" y="7" width="4.5" height="14" rx="1.5" fill="#46d3ff"/><rect x="16" y="2" width="4.5" height="19" rx="1.5" fill="#6fe58f"/></svg>'
)
CHECK_ICON = (
    '<svg viewBox="0 0 48 48" width="34" height="34" fill="none" stroke="#7fe3ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="24" cy="24" r="16"/><path d="M16 24.5l6 6 11-12"/></svg>'
)
DOC_ICON = (
    '<svg viewBox="0 0 48 48" width="32" height="32" fill="none" stroke="#7fb4ff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 6h14l8 8v28H14Z"/><path d="M28 6v8h8M20 24h12M20 31h12M20 38h8"/></svg>'
)
ARROW_ICON = (
    '<svg viewBox="0 0 48 48" width="32" height="32" fill="none" stroke="#7fe3ff" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M24 36V12M14 21l10-10 10 10"/></svg>'
)


def _wave_icon():
    heights = [10, 20, 34, 24, 44, 30, 56, 30, 44, 24, 34, 20, 10]
    bars = "".join(
        f'<rect class="eq" style="animation-delay:{i * .08:.2f}s" x="{i * 8 + 1}" y="{30 - h / 2:g}" width="4" height="{h}" rx="2" '
        f'fill="url(#wg)"/>' for i, h in enumerate(heights)
    )
    return (
        '<svg viewBox="0 0 106 60" width="96" height="54" xmlns="http://www.w3.org/2000/svg"><defs>'
        '<linearGradient id="wg" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#46d3ff"/>'
        f'<stop offset="1" stop-color="#b17cff"/></linearGradient></defs>{bars}</svg>'
    )


WAVE_ICON = _wave_icon()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea { font-family: 'Tajawal', 'IBM Plex Sans Arabic', sans-serif !important; }
.stApp {
  direction: rtl; text-align: right; color: #e6efff; isolation: isolate;
  background:
    radial-gradient(ellipse 60% 45% at 0% 0%, #0c3f7e 0%, transparent 70%),
    radial-gradient(ellipse 55% 50% at 100% 22%, #5b1fa3 0%, transparent 70%),
    radial-gradient(ellipse 55% 45% at 0% 100%, #3d1a86 0%, transparent 70%),
    radial-gradient(ellipse 50% 40% at 100% 100%, #123877 0%, transparent 70%),
    #050b27;
}
.stApp::before {
  content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
  background: url("data:image/svg+xml;utf8,@@LINES@@") center / 100% 100% no-repeat; opacity: .8;
  -webkit-mask-image: linear-gradient(90deg, #000, transparent 38%, transparent 62%, #000);
  mask-image: linear-gradient(90deg, #000, transparent 38%, transparent 62%, #000);
}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"], [data-testid="stHeader"], [data-testid="stDecoration"], .stAppToolbar,
#MainMenu, footer, .stDeployButton, .stAppDeployButton, [data-testid="stStatusWidget"],
[data-testid="manage-app-button"], [class*="viewerBadge"], [class*="_profileContainer"],
a[href*="streamlit.io"], button[title="View fullscreen"] { display: none !important; }
.block-container { max-width: 860px; padding: 1rem 1rem 3rem; animation: nq-in .7s ease both; }
@keyframes nq-in { from { opacity: 0; transform: translateY(14px); } }
.stMarkdown p, .stMarkdown li { unicode-bidi: plaintext; }
.eq { transform-box: fill-box; transform-origin: center; animation: nq-eq 1.8s ease-in-out infinite; }
@keyframes nq-eq { 50% { transform: scaleY(.7); } }

.brand { text-align: center; padding-top: .4rem; }
.logo-img { display: block; width: min(100%, 600px); height: auto; margin: 0 auto;
  filter: drop-shadow(0 0 18px rgba(120,180,255,.45)); }
.wordmark { direction: ltr; display: flex; width: 100%; align-items: center; justify-content: center; gap: .16em;
  font-size: clamp(2.7rem, 13.5vw, 5.4rem); filter: drop-shadow(0 0 14px rgba(120,180,255,.5)); }
.wordmark .lt { height: .92em; width: auto; flex: none; }
.wordmark .wv { flex: 1 1 0; min-width: 24px; max-width: 160px; height: .7em; }
.hero { text-align: center; padding: .4rem 0 1.1rem; }
.hero h1 { font-size: clamp(1.25rem, 4.6vw, 2.1rem); font-weight: 800; margin: .4rem 0 0; padding: 0; color: #8fdcff;
  text-shadow: 0 0 18px rgba(79,216,255,.35); line-height: 1.5; }
.hero h1 .w { color: #fff; }

.st-key-upload_card {
  border: 3px dashed #4fd8ff; border-radius: 30px; padding: 1.5rem 1.2rem 1.2rem; margin: .4rem 0 1.2rem;
  background: rgba(8,16,56,.38);
  box-shadow: 0 0 20px rgba(79,216,255,.4), inset 0 0 30px rgba(79,216,255,.1);
  backdrop-filter: blur(6px); transition: box-shadow .3s;
}
.st-key-upload_card:hover { box-shadow: 0 0 34px rgba(79,216,255,.65), inset 0 0 36px rgba(79,216,255,.16); }
.up-head { text-align: center; }
.up-head svg { filter: drop-shadow(0 0 14px rgba(90,170,255,.6)); }
.up-head h2 { color: #fff; font-size: 1.7rem; font-weight: 800; margin: .5rem 0 .25rem; padding: 0; line-height: 1.4; }
.up-head p { color: #aebfe6; font-weight: 400; opacity: .8; margin: 0 0 .9rem; font-size: .88rem; }
.pill { display: inline-flex; align-items: center; gap: .5rem; padding: .4rem 1.1rem; margin: .2rem .3rem .8rem;
  border-radius: 99px; color: #fff; font-weight: 700; font-size: .95rem; direction: ltr;
  background: linear-gradient(135deg, rgba(70,100,185,.5), rgba(60,45,130,.55));
  border: 1px solid rgba(130,175,255,.55); box-shadow: inset 0 1px 0 rgba(255,255,255,.18), 0 0 12px rgba(90,130,255,.25); }
.limit-note { color: #8fa4d4; font-size: .8rem; text-align: center; margin-top: .6rem; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
  border-radius: 18px; background: rgba(255,255,255,.05); border: 1px solid rgba(79,216,255,.4);
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button {
  border-radius: 12px; border: 1px solid rgba(79,216,255,.6); background: rgba(79,216,255,.12); color: #fff;
}
div[data-testid="stTextInput"] label p { color: #cfe0ff; }
div[data-testid="stTextInputRootElement"] { position: relative; border-radius: 14px; background: rgba(255,255,255,.08) !important;
  border: 1px solid rgba(120,170,255,.5) !important; }
div[data-testid="stTextInputRootElement"]:focus-within { border-color: #4fd8ff !important; box-shadow: 0 0 12px rgba(79,216,255,.35); }
div[data-testid="stTextInputRootElement"] [data-baseweb="base-input"], div[data-testid="stTextInputRootElement"] [data-baseweb="input"] { background: transparent !important; }
div[data-testid="stTextInput"] input { color: #fff !important; -webkit-text-fill-color: #fff !important; caret-color: #4fd8ff;
  background: transparent !important; padding-left: 7.5rem; font-weight: 500; }
div[data-testid="stTextInput"] input::placeholder { color: #8fa4d4 !important; -webkit-text-fill-color: #8fa4d4 !important; opacity: 1; }
div[data-testid="InputInstructions"] { position: absolute !important; left: 10px; right: auto; top: 50%; bottom: auto; transform: translateY(-50%);
  font-size: .7rem; color: #8fa4d4; pointer-events: none; direction: ltr; white-space: nowrap; }
.file-chip { background: rgba(255,255,255,.06); border: 1px solid rgba(79,216,255,.35); border-radius: 16px;
  padding: .7rem 1rem; margin: .4rem 0 .8rem; color: #dbe7ff; font-size: .95rem; unicode-bidi: plaintext; }
.file-chip .ok { color: #5df0c0; font-weight: 700; display: block; margin-bottom: .15rem; }
.stButton > button[kind="primary"] {
  width: 100%; border: 0; border-radius: 16px; min-height: 3.1rem; color: #fff; font-weight: 800; font-size: 1.08rem;
  background: linear-gradient(100deg, #1fb5ff, #6a63ff 55%, #b05cff);
  box-shadow: 0 0 22px rgba(106,99,255,.5);
}
.stButton > button[kind="primary"]:hover { border: 0; color: #fff; filter: brightness(1.1); }
.stButton > button:disabled { opacity: .45; }
.stButton > button:not([kind="primary"]) { border-radius: 12px; border: 1px solid rgba(79,216,255,.5); background: rgba(79,216,255,.1); color: #fff; }

.prog { margin: 1.2rem 0; padding: 1rem .6rem; }
.prog-row { display: flex; direction: ltr; align-items: center; gap: 1rem; }
.p-drop { position: relative; flex: none; width: 84px; height: 112px; filter: drop-shadow(0 0 14px rgba(70,170,255,.65)); }
.p-drop svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.p-drop b { position: absolute; left: 0; right: 0; top: 54%; text-align: center; color: #fff; font-size: 1.15rem; font-weight: 800; text-shadow: 0 1px 6px rgba(0,20,60,.8); }
.p-main { flex: 1; min-width: 0; }
.p-title { direction: rtl; display: flex; justify-content: space-between; align-items: baseline; color: #cfe0ff; font-size: 1.05rem; margin-bottom: .5rem; }
.p-title b { color: #fff; font-size: 1.5rem; font-weight: 800; direction: ltr; text-shadow: 0 0 12px rgba(79,216,255,.5); }
.pbar { height: 32px; border-radius: 99px; padding: 4px; border: 1.5px solid transparent;
  background: linear-gradient(#071240, #071240) padding-box, linear-gradient(90deg, #4fb8ff, #a56bff) border-box; }
.pfill { height: 100%; border-radius: 99px; position: relative; overflow: hidden; transition: width 1.4s ease;
  background: linear-gradient(90deg, #5fe0ff, #6aa5ff 55%, #b58bff); box-shadow: 0 0 14px rgba(110,170,255,.7); }
.pfill::after { content: ""; position: absolute; inset: 0; background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 60 20' preserveAspectRatio='none'><path d='M0 10Q15 0 30 10T60 10' fill='none' stroke='white' stroke-opacity='.55' stroke-width='3'/></svg>") repeat-x center / 60px 100%;
  animation: nq-wave 1.6s linear infinite; }
@keyframes nq-wave { to { background-position: -60px center; } }
.p-sub { direction: rtl; display: flex; justify-content: flex-start; color: #8fb8ff; font-size: .8rem; margin-top: .35rem; }
.tl { display: flex; direction: ltr; align-items: flex-start; margin-top: 1.4rem; }
.tstep { flex: none; width: 112px; text-align: center; color: #dbe7ff; font-size: .82rem; line-height: 1.5; }
.tcirc { width: 62px; height: 62px; border-radius: 50%; margin: 0 auto .5rem; display: flex; align-items: center; justify-content: center;
  border: 2px solid transparent; background: linear-gradient(#0a1648, #0a1648) padding-box, linear-gradient(135deg, #4fd8ff, #a56bff) border-box;
  box-shadow: 0 0 16px rgba(90,150,255,.45); }
.tstep.dim .tcirc { opacity: .5; box-shadow: none; }
.tstep.on .tcirc { animation: nq-pulse 1.5s ease-in-out infinite; }
@keyframes nq-pulse { 50% { box-shadow: 0 0 0 9px rgba(79,216,255,.12), 0 0 22px rgba(90,150,255,.6); } }
.tstep.wave { opacity: 1; } .tstep.wave.dim { opacity: .5; }
.tstep.wave .wv-box { height: 62px; display: flex; align-items: center; justify-content: center; margin-bottom: .5rem; filter: drop-shadow(0 0 10px rgba(140,120,255,.6)); }
.cn { flex: 1; height: 2px; margin-top: 31px; background: linear-gradient(90deg, #4fd8ff, #8a6bff); box-shadow: 0 0 10px rgba(110,170,255,.7); }
.status-note { color: #8fa4d4; font-size: .8rem; text-align: center; margin-top: .8rem; }

.st-key-side_box { border: 1.5px solid #4fd8ff; border-radius: 14px; padding: .8rem 1.5rem; margin: .5rem 0 .8rem;
  background: rgba(79,216,255,.1); box-shadow: 0 0 14px rgba(79,216,255,.25); overflow: hidden; }
.st-key-side_box label, .st-key-side_box [data-testid="stWidgetLabel"] { width: 100%; }
.st-key-side_box p { color: #fff !important; font-weight: 700; font-size: 1rem; margin: 0; }
.section-title { color: #fff; font-size: 1.35rem; font-weight: 800; margin: 1.4rem 0 .6rem; text-shadow: 0 0 14px rgba(79,216,255,.25); }
.res-file { color: #9db5e6; font-size: .85rem; margin-bottom: .4rem; unicode-bidi: plaintext; }
.stats { display: flex; gap: .7rem; margin: .4rem 0 1rem; }
.stat { flex: 1; text-align: center; padding: .9rem .4rem; border-radius: 22px; background: rgba(255,255,255,.06);
  border: 1px solid rgba(120,170,255,.3); box-shadow: 0 0 16px rgba(80,120,255,.15); }
.stat b { display: block; color: #8fdcff; font-size: 1.5rem; font-weight: 800; }
.stat span { color: #b9c9ea; font-size: .82rem; }
[data-testid="stExpander"] { border: 1px solid rgba(120,170,255,.3); border-radius: 18px; background: rgba(255,255,255,.05); }
[data-testid="stExpander"] details { border: 0; background: transparent !important; }
[data-testid="stExpander"] summary { background: rgba(255,255,255,.08) !important; border-radius: 18px; color: #fff !important; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color: #fff !important; font-weight: 700; }
[data-testid="stExpander"] summary svg { color: #fff !important; fill: #fff !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { background: transparent !important; color: #e6efff; }
.tx-title { color: #8fdcff; font-weight: 800; margin: .8rem 0 .3rem; font-size: .95rem; }
.tx-box { white-space: pre-wrap; unicode-bidi: plaintext; background: rgba(255,255,255,.06); border-radius: 12px;
  border-right: 3px solid #4fd8ff; padding: .8rem 1rem; color: #e6efff; line-height: 1.9; font-size: .95rem; }
div[data-testid="stCheckbox"] p { color: #dbe7ff; }
.q-row { background: rgba(255,255,255,.06); border-radius: 16px; padding: .65rem 1rem; margin: .4rem 0;
  border: 1px solid rgba(120,170,255,.28); color: #e6efff; unicode-bidi: plaintext; }
.q-time { color: #6fe0ff; font-weight: 800; margin-left: .7rem; }
@media (max-width: 520px) {
  .tstep { width: 92px; font-size: .74rem; } .tcirc { width: 54px; height: 54px; } .cn { margin-top: 27px; }
  .p-drop { width: 70px; height: 94px; }
}
</style>
""".replace("@@LINES@@", BG_LINES)


def find_logo():
    """يبحث عن ملف الشعار بجانب app.py وفي مجلد التشغيل (WebP الأخف أولاً ثم PNG)."""
    folders = []
    for folder in (Path(__file__).resolve().parent, Path.cwd()):
        if folder not in folders:
            folders.append(folder)
    for name in ("naqi_logo_dark.webp", "naqi_logo_dark.png", "naqi_logo.png"):
        for folder in folders:
            path = folder / name
            if path.is_file():
                return path
    return None


@st.cache_data(show_spinner=False)
def _logo_data_uri(path_str, mtime):
    """يُحوَّل الملف إلى data-URI مرة واحدة؛ يتغير المفتاح (mtime) فور استبدال الصورة فيُعاد تحميلها."""
    path = Path(path_str)
    mime = "image/webp" if path.suffix == ".webp" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def build_brand():
    path = find_logo()
    if path is not None:
        try:
            uri = _logo_data_uri(str(path), path.stat().st_mtime)
            return f'<div class="brand"><img class="logo-img" alt="NAQI" decoding="async" src="{uri}"></div>'
        except OSError:
            pass
    return (
        '<div class="brand"><div class="wordmark">'
        f'{wave_svg("l")}{letter_svg("N")}{letter_svg("A")}{letter_svg("Q")}{letter_svg("I")}{wave_svg("r")}'
        '</div></div>'
    )


HEADER = (
    f'{build_brand()}<div class="hero">'
    '<h1>مساعدك الذكي لتفريغ المحاضرات <span class="w">وتلخيصها</span></h1></div>'
)

UPLOAD_HEAD = (
    f'<div class="up-head">{CLOUD_ICON}<h2>ارفع تسجيلك الصوتي هنا</h2>'
    '<p>أو اسحب الملف وأفلته في هذه المنطقة</p>'
    f'<span class="pill">M4A {NOTE_ICON}</span><span class="pill">WAV {BARS_ICON}</span>'
    f'<span class="pill">MP3 {NOTE_ICON}</span></div>'
)
UPLOAD_FOOT = (
    f'<div class="limit-note">الحد الأقصى {MAX_MB} ميجابايت و{MAX_MINUTES} دقيقة</div>'
)
FOOTER = ""


def job_percent(job):
    """نسبة تقديرية (Gemini لا يُرجع تقدماً حقيقياً): بداية سريعة ثم زحف ناعم لا يتوقف عند 90."""
    if job["status"] != "running":
        return 100
    elapsed = time.time() - job["created"]
    if job["stage"] == "preparing":
        return min(10, int(elapsed * 3))
    expected = estimate_seconds(job.get("duration"), job.get("with_tx", True))
    fast = 70 * (1 - math.exp(-2.2 * elapsed / expected))
    crawl = 19 * (1 - math.exp(-max(0.0, elapsed - expected) / (3 * expected)))
    return min(99, int(10 + fast + crawl))


def fill_drop(percent):
    """قطرة زجاجية تمتلئ بالماء بحسب النسبة."""
    level = 76 - 70 * percent / 100
    path = "M30 4C30 4 6 34 6 52a24 24 0 0 0 48 0C54 34 30 4 30 4Z"
    return (
        '<svg viewBox="0 0 60 80" xmlns="http://www.w3.org/2000/svg"><defs>'
        f'<clipPath id="fc"><path d="{path}"/></clipPath>'
        '<linearGradient id="fw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7fd2ff"/>'
        '<stop offset="1" stop-color="#3a63d8"/></linearGradient></defs>'
        f'<path d="{path}" fill="#16307a" fill-opacity=".85"/>'
        f'<g clip-path="url(#fc)"><rect x="0" y="{level:.1f}" width="60" height="80" fill="url(#fw)"/>'
        f'<path d="M0 {level:.1f}q7.5-5 15 0t15 0 15 0 15 0" fill="none" stroke="#fff" stroke-opacity=".6" stroke-width="1.6"/></g>'
        f'<path d="{path}" fill="none" stroke="#8fd8ff" stroke-opacity=".9" stroke-width="1.8"/>'
        '<ellipse cx="20" cy="42" rx="3.4" ry="8" fill="#fff" fill-opacity=".45" transform="rotate(16 20 42)"/></svg>'
    )


def steps_html(active, percent=0, last_log=""):
    done0 = active > 0
    c0 = CHECK_ICON if done0 else ARROW_ICON
    cls0 = "" if done0 else "on"
    cls1 = "wave" + ("" if active >= 1 else " dim")
    note = "نوشك على الانتهاء... قد يتأخر قليلاً عند ازدحام الخدمة." if percent >= 90 else ""
    return (
        '<div class="prog"><div class="prog-row">'
        f'<div class="p-main"><div class="p-title"><span>جاري تحليل المحاضرة...</span><b>{percent}%</b></div>'
        f'<div class="pbar"><div class="pfill" style="width:{max(percent, 4)}%"></div></div>'
        f'<div class="p-sub"><span>{100 - percent}% متبقٍ</span></div></div></div>'
        '<div class="tl">'
        f'<div class="tstep {cls0}"><div class="tcirc">{c0}</div>تم تجهيز الملف</div><div class="cn"></div>'
        f'<div class="tstep {cls1}"><div class="wv-box">{WAVE_ICON}</div>جاري التحليل والتلخيص</div><div class="cn"></div>'
        f'<div class="tstep dim"><div class="tcirc">{DOC_ICON}</div>عرض النتائج</div></div>'
        f'<div class="status-note">{note}</div></div>'
    )


def stats_html(cards):
    items = "".join(f'<div class="stat"><b>{v}</b><span>{l}</span></div>' for v, l in cards)
    return f'<div class="stats">{items}</div>'



# ---------------- عرض الحالة والنتائج ----------------
def current_file_info(audio_file):
    """تُحسب مدة الملف مرة واحدة فقط لكل ملف، لا عند كل إعادة تشغيل للصفحة."""
    key = f"{audio_file.name}|{audio_file.size}"
    info = st.session_state.get("file_info")
    if info and info["key"] == key:
        return info
    data = audio_file.getvalue()
    try:
        duration = get_audio_duration(data, audio_file.name)
    except Exception:
        duration = None
    info = {
        "key": key,
        "name": audio_file.name,
        "size_mb": len(data) / (1024 * 1024),
        "duration": duration,
    }
    st.session_state["file_info"] = info
    return info


def play_segment(job, start):
    try:
        st.audio(job["audio"], format=job["mime"], start_time=int(start), autoplay=True)
    except TypeError:
        st.audio(job["audio"], format=job["mime"], start_time=int(start))


@st.fragment(run_every=2)
def job_status_panel(job_id):
    """يتحدث كل ثانيتين دون إعادة تحميل الصفحة، وعند الانتهاء يعرض النتائج."""
    job = JOBS.get(job_id)
    if job is None or job["status"] != "running":
        st.rerun()
        return
    active = {"preparing": 0, "analyzing": 1, "complete": 2}.get(job["stage"], 0)
    last_log = job["log"][-1] if job["log"] else ""
    st.markdown(
        steps_html(active, job_percent(job), last_log), unsafe_allow_html=True
    )


@st.fragment
def show_results(job_id):
    """داخل fragment: الضغط على زر أو مفتاح لا يعيد تشغيل الصفحة كلها (أسرع)."""
    job = JOBS.get(job_id)
    result = job["result"] if job else None
    if not result:
        return
    if result["status"] != "ok":
        st.error(result.get("message", "حدث خطأ غير متوقع."))
        with st.expander("التفاصيل التقنية"):
            st.code(result.get("detail", "لا توجد تفاصيل إضافية"))
            if job["log"]:
                st.code("\n".join(job["log"]))
        return

    segments = result["segments"]
    total = sum(s["end"] - s["start"] for s in segments)
    useful = sum(s["end"] - s["start"] for s in segments if s["relevant"])
    n_relevant = sum(1 for s in segments if s["relevant"])
    side_pct = round(100 * (total - useful) / total) if total else 0

    st.markdown('<div class="section-title">💧 نتيجة التنقية</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="res-file">🎵 {html.escape(job["name"])}</div>', unsafe_allow_html=True)
    st.markdown(
        stats_html([
            (n_relevant, "مقاطع مهمة"),
            (fmt(useful), "مدة المهم"),
            (f"{side_pct}%", "كلام جانبي مستبعد"),
        ]),
        unsafe_allow_html=True,
    )
    if not result.get("subject"):
        st.info("لم يُكتب اسم المادة؛ قد يؤثر ذلك في دقة تصنيف المقاطع.")
    if sum(s["confidence"] for s in segments) / len(segments) < 0.6:
        st.warning("درجة الثقة منخفضة (جودة الصوت أو وضوح الكلام)؛ راجع المقاطع قبل الاعتماد عليها.")

    with st.container(key="side_box"):
        show_all = st.toggle("اعرض المقاطع الجانبية أيضاً", value=False, key="show_side")
    for item in segments:
        if not (item["relevant"] or show_all):
            continue
        label = "مهم" if item["relevant"] else "جانبي"
        with st.expander(
            f"{'💧' if item['relevant'] else '◦'} {label}  |  {fmt(item['start'])} – {fmt(item['end'])}",
            expanded=item["relevant"],
        ):
            st.write(item["summary"] or "لا يوجد ملخص لهذا المقطع.")
            if item.get("transcript"):
                st.markdown('<div class="tx-title">📝 التفريغ النصي</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="tx-box">{html.escape(item["transcript"])}</div>', unsafe_allow_html=True)
            st.caption(f"درجة الثقة: {item['confidence']:.0%}")
            if st.button("▶ استمع من هنا", key=f"play_{item['start']}"):
                st.session_state["play_key"] = item["start"]
            if st.session_state.get("play_key") == item["start"]:
                play_segment(job, item["start"])

    st.markdown('<div class="section-title">❓ الأسئلة المطروحة في المحاضرة</div>', unsafe_allow_html=True)
    questions = result.get("questions", [])
    if not questions:
        st.write("لم تُرصد أسئلة في هذا التسجيل.")
    for q in questions:
        st.markdown(
            f'<div class="q-row"><span class="q-time">{fmt(q["time"])}</span>{html.escape(q["text"])}</div>',
            unsafe_allow_html=True,
        )


# ---------------- الصفحة ----------------
st.set_page_config(
    page_title="NAQI | تفريغ وتلخيص المحاضرات",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HEADER, unsafe_allow_html=True)

try:
    api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("مفتاح Gemini غير مضبوط. أضف GEMINI_API_KEY في إعدادات Secrets في Streamlit.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_client(key):
    from google import genai
    from google.genai import types

    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))


@st.cache_resource(show_spinner=False)
def job_store():
    """مخزن في ذاكرة الخادم يشترك فيه كل الزوار، فتبقى النتيجة بعد تحديث الصفحة."""
    return {}


client = get_client(api_key)
JOBS = job_store()

job_id = st.query_params.get("job")
job = JOBS.get(job_id) if job_id else None
if job_id and job is None:
    st.warning("هذه النتيجة لم تعد محفوظة (تُحذف بعد ساعتين أو عند إعادة تشغيل الخدمة). ارفع التسجيل من جديد.")
    del st.query_params["job"]
busy = bool(job and job["status"] == "running")

with st.container(key="upload_card"):
    st.markdown(UPLOAD_HEAD, unsafe_allow_html=True)
    # بلا فلتر للصيغ: نفحص الصيغة بأنفسنا ونُظهر رسالة واضحة (رفض Streamlit الصامت كان يخفي السبب)
    audio_file = st.file_uploader("اختيار التسجيل الصوتي", label_visibility="collapsed")
    st.markdown(UPLOAD_FOOT, unsafe_allow_html=True)

subject = st.text_input(
    "اسم المادة (اختياري)", placeholder="مثال: مقدمة في الذكاء الاصطناعي"
)
with_tx = st.checkbox("إضافة التفريغ النصي لكل مقطع (أبطأ قليلاً)", value=True, key="with_tx")

ready = False
info = None
suffix = ""
if audio_file:
    suffix = Path(audio_file.name).suffix.lower()
    info = current_file_info(audio_file)
    duration_label = fmt(info["duration"]) if info["duration"] else "غير معروفة"
    st.markdown(
        f'<div class="file-chip"><span class="ok">✅ تم استلام الملف</span>'
        f'🎵 <b>{html.escape(info["name"])}</b> · {info["size_mb"]:.1f} MB · {duration_label}</div>',
        unsafe_allow_html=True,
    )
    if suffix not in MIME:
        st.error(f"صيغة الملف ({suffix or 'غير معروفة'}) غير مدعومة. الصيغ المدعومة: {FORMATS_TEXT}")
    elif info["size_mb"] > MAX_MB:
        st.error(f"حجم الملف يتجاوز الحد الأقصى ({MAX_MB} MB). قصّ التسجيل أو اضغطه.")
    elif info["duration"] and info["duration"] > MAX_MINUTES * 60:
        st.error(
            f"مدة التسجيل {fmt(info['duration'])}، والحد الأقصى في النسخة الحالية "
            f"{MAX_MINUTES} دقيقة. اختر تسجيلاً أقصر."
        )
    else:
        ready = True
else:
    st.session_state.pop("file_info", None)

run_analysis = st.button(
    "💧 ابدأ تنقية المحاضرة", type="primary", disabled=not ready or busy
)

if run_analysis and ready:
    st.session_state.pop("play_key", None)
    job_id = start_job(
        JOBS, client, audio_file.getvalue(), audio_file.name, suffix, subject, info["duration"], with_tx
    )
    st.query_params["job"] = job_id  # الرقم في الرابط يعيد النتيجة بعد التحديث
    job = JOBS[job_id]

if job:
    if job["status"] == "running":
        job_status_panel(job["id"])
    else:
        show_results(job["id"])

