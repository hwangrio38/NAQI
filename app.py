"""NAQI: تحويل تسجيل المحاضرة إلى مقاطع منظّمة وملخّصة."""
import html
import json
import math
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

# ---------------- إعدادات التطبيق ----------------
MODEL = os.environ.get("NAQI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.environ.get("NAQI_FALLBACK_MODEL", "gemini-3.6-flash")
FALLBACK_MODEL_2 = os.environ.get("NAQI_FALLBACK_MODEL_2", "gemini-2.5-flash")
MODELS = [m for i, m in enumerate([MODEL, FALLBACK_MODEL, FALLBACK_MODEL_2]) if m and m not in [MODEL, FALLBACK_MODEL, FALLBACK_MODEL_2][:i]]
MAX_MB = 25
MAX_MINUTES = 60
MAX_RETRIES = 7
TIMEOUT_MS = 100_000      # مهلة كل طلب إلى Gemini (بالملي ثانية) حتى لا يعلق للأبد
JOB_DEADLINE_S = 300
HEDGE_S = 12            # إن لم يصل رد خلال هذه المدة نرسل لنموذج ثانٍ بالتوازي     # أقصى زمن كلي للمعالجة قبل إظهار الخطأ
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
- Do NOT transcribe the whole lecture. Return only segments, short summaries and questions.
- Aim for segments of roughly 2 to 8 minutes, at most 12 segments.
- Use only what is said in the audio. Never invent facts.
- Times are integer seconds from the start of the audio. start < end.
- Summary: ONE short Arabic sentence (max 25 words), plain Modern Standard Arabic.
- If you are unsure, set "relevant" to true and lower "confidence".
- Keep English technical terms in English letters (e.g. Machine Learning).
- If the audio is noisy, still do your best and lower "confidence". Never refuse.
- Also list questions asked to the class (max 10) with their time, each under 20 words.
FORMAT: return ONLY valid JSON, no extra text:
{{"segments": [{{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "summary": "..."}}],
 "questions": [{{"time": 120, "text": "..."}}]}}
"""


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
    kwargs = {"response_mime_type": "application/json"}
    if low_thinking:
        # أقل مستوى «تفكير» داخلي يختصر زمن الاستجابة في هذه المهمة.
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        except Exception:
            pass
    return types.GenerateContentConfig(**kwargs)


def build_audio_part(client, audio_bytes, suffix):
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


def process(client, audio_bytes, suffix, subject, duration=None,
            stage_callback=None, log_callback=None):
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
        audio_part, uploaded = build_audio_part(client, audio_bytes, suffix)

        stage("analyzing")
        length = f"{int(duration)} seconds" if duration else "unknown"
        prompt = PROMPT.format(subject=subject.strip() or "unspecified", length=length)
        max_seconds = (duration if duration else MAX_MINUTES * 60) + 5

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
                finished, _ = wait(list(pending), timeout=HEDGE_S, return_when=FIRST_COMPLETED)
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
            stage_callback=lambda s: job.update(stage=s),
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


def start_job(jobs, client, audio_bytes, name, suffix, subject, duration):
    purge_jobs(jobs)
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "name": name, "suffix": suffix, "subject": subject.strip(),
        "duration": duration, "audio": audio_bytes,
        "mime": MIME.get(suffix, "audio/mpeg"),
        "status": "running", "stage": "preparing", "log": [],
        "created": time.time(), "result": None,
    }
    jobs[job_id] = job
    threading.Thread(target=run_job, args=(job, client), daemon=True).start()
    return job_id


# ---------------- عناصر التصميم (SVG) ----------------
def drop_svg(width, style=""):
    """قطرة ماء لامعة. تكرر المعرّف dg عمداً؛ التعريف واحد في كل المواضع."""
    height = int(width * 1.33)
    return (
        f'<svg viewBox="0 0 60 80" width="{width}" height="{height}" style="{style}" '
        'xmlns="http://www.w3.org/2000/svg"><defs>'
        '<radialGradient id="dg" cx=".35" cy=".3" r=".8"><stop offset="0" stop-color="#ffffff"/>'
        '<stop offset=".35" stop-color="#d3e5fc"/><stop offset=".75" stop-color="#93b8e8"/>'
        '<stop offset="1" stop-color="#6e97d6"/></radialGradient></defs>'
        '<path d="M30 4C30 4 6 34 6 52a24 24 0 0 0 48 0C54 34 30 4 30 4Z" fill="url(#dg)" '
        'stroke="#ffffff" stroke-opacity=".8" stroke-width="1.5"/>'
        '<ellipse cx="21" cy="47" rx="4.5" ry="10" fill="#ffffff" fill-opacity=".85" '
        'transform="rotate(16 21 47)"/>'
        '<path d="M35 72a19 19 0 0 0 15-15" fill="none" stroke="#ffffff" stroke-opacity=".65" '
        'stroke-width="2.4" stroke-linecap="round"/></svg>'
    )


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


# حرف Q على شكل قطرة ماء بذيل صغير
Q_DROP = (
    '<svg class="q-drop" viewBox="0 0 64 74" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="qg" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#eef5ff"/><stop offset="1" stop-color="#6f9bd6"/></linearGradient></defs>'
    '<path d="M32 3C32 3 9 30 9 46a23 23 0 0 0 46 0C55 30 32 3 32 3Z" '
    'fill="url(#qg)" stroke="#2f4a82" stroke-width="5" stroke-linejoin="round"/>'
    '<path d="M41 57L57 71" stroke="#2f4a82" stroke-width="7" stroke-linecap="round"/>'
    '<ellipse cx="24" cy="40" rx="5" ry="9" fill="#ffffff" fill-opacity=".75" transform="rotate(20 24 40)"/></svg>'
)

# سحابة الرفع مع شرارات صغيرة كما في التصميم المرجعي
CLOUD_ICON = (
    '<svg viewBox="0 0 84 48" width="96" height="55" fill="none" stroke="#4a63a0" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M8 12l5 4M4 22l6 1M18 4l2 6" stroke-width="2.4" stroke="#6f93cf"/>'
    '<g transform="translate(18 0)"><path d="M20 38h-2a10 10 0 0 1-1.6-19.9A15 15 0 0 1 45.5 15 '
    '11.5 11.5 0 0 1 46 38h-2"/><path d="M32 42V22M25 29l7-7 7 7"/></g></svg>'
)
WAVE_ICON = (
    '<svg viewBox="0 0 20 14" width="16" height="12" fill="#425f99">'
    '<rect x="1" y="4" width="2.5" height="6" rx="1"/><rect x="5.5" y="1" width="2.5" height="12" rx="1"/>'
    '<rect x="10" y="3" width="2.5" height="8" rx="1"/><rect x="14.5" y="5" width="2.5" height="4" rx="1"/></svg>'
)
RIPPLE = (
    '<svg viewBox="0 0 200 50" width="200" height="50" fill="none" stroke="#8fb0e3" stroke-width="2">'
    '<ellipse cx="100" cy="30" rx="20" ry="6" stroke-opacity=".7"/>'
    '<ellipse cx="100" cy="30" rx="44" ry="12" stroke-opacity=".45"/>'
    '<ellipse cx="100" cy="30" rx="74" ry="18" stroke-opacity=".25"/></svg>'
)


def build_deco():
    spots = [(6, "left:12%", 36), (9, "right:8%", 30), (21, "right:3%", 26), (34, "left:3%", 44),
             (52, "right:3%", 34), (66, "left:5%", 28), (82, "right:9%", 40)]
    items = "".join(drop_svg(w, f"top:{t}%;{side}") for t, side, w in spots)
    return ""


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Montserrat:wght@700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans Arabic', sans-serif; }
.stApp {
  direction: rtl; text-align: right; color: #243b68; isolation: isolate;
  background: linear-gradient(160deg, #f3f8ff 0%, #f6f1ff 48%, #eefaf8 100%);
}
.stApp::before {
  content: ""; position: fixed; inset: -20%; z-index: -2; pointer-events: none; filter: blur(60px);
  background:
    radial-gradient(circle at 20% 25%, rgba(120,160,255,.45), transparent 32%),
    radial-gradient(circle at 80% 18%, rgba(190,140,255,.38), transparent 30%),
    radial-gradient(circle at 70% 80%, rgba(90,210,200,.34), transparent 34%),
    radial-gradient(circle at 15% 85%, rgba(255,170,210,.28), transparent 30%);
  animation: nq-aurora 22s ease-in-out infinite alternate;
}
@keyframes nq-aurora { to { transform: translate(4%, -3%) rotate(6deg) scale(1.08); } }
.stApp::after {
  content: ""; position: fixed; left: 0; right: 0; bottom: 0; height: 24vh; z-index: -1; pointer-events: none;
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 980 200' preserveAspectRatio='none'><defs><linearGradient id='g' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='%236f8fe0' stop-opacity='.55'/><stop offset='1' stop-color='%23a58be8' stop-opacity='.1'/></linearGradient></defs><g fill='url(%23g)'><rect x='2' y='160' width='7' height='40' rx='3.5'/><rect x='16' y='124' width='7' height='76' rx='3.5'/><rect x='30' y='75' width='7' height='125' rx='3.5'/><rect x='44' y='34' width='7' height='166' rx='3.5'/><rect x='58' y='31' width='7' height='169' rx='3.5'/><rect x='72' y='20' width='7' height='180' rx='3.5'/><rect x='86' y='11' width='7' height='189' rx='3.5'/><rect x='100' y='44' width='7' height='156' rx='3.5'/><rect x='114' y='67' width='7' height='133' rx='3.5'/><rect x='128' y='101' width='7' height='99' rx='3.5'/><rect x='142' y='163' width='7' height='37' rx='3.5'/><rect x='156' y='115' width='7' height='85' rx='3.5'/><rect x='170' y='84' width='7' height='116' rx='3.5'/><rect x='184' y='56' width='7' height='144' rx='3.5'/><rect x='198' y='35' width='7' height='165' rx='3.5'/><rect x='212' y='16' width='7' height='184' rx='3.5'/><rect x='226' y='23' width='7' height='177' rx='3.5'/><rect x='240' y='53' width='7' height='147' rx='3.5'/><rect x='254' y='78' width='7' height='122' rx='3.5'/><rect x='268' y='119' width='7' height='81' rx='3.5'/><rect x='282' y='143' width='7' height='57' rx='3.5'/><rect x='296' y='130' width='7' height='70' rx='3.5'/><rect x='310' y='109' width='7' height='91' rx='3.5'/><rect x='324' y='68' width='7' height='132' rx='3.5'/><rect x='338' y='68' width='7' height='132' rx='3.5'/><rect x='352' y='60' width='7' height='140' rx='3.5'/><rect x='366' y='54' width='7' height='146' rx='3.5'/><rect x='380' y='69' width='7' height='131' rx='3.5'/><rect x='394' y='92' width='7' height='108' rx='3.5'/><rect x='408' y='134' width='7' height='66' rx='3.5'/><rect x='422' y='143' width='7' height='57' rx='3.5'/><rect x='436' y='138' width='7' height='62' rx='3.5'/><rect x='450' y='119' width='7' height='81' rx='3.5'/><rect x='464' y='106' width='7' height='94' rx='3.5'/><rect x='478' y='80' width='7' height='120' rx='3.5'/><rect x='492' y='73' width='7' height='127' rx='3.5'/><rect x='506' y='52' width='7' height='148' rx='3.5'/><rect x='520' y='71' width='7' height='129' rx='3.5'/><rect x='534' y='82' width='7' height='118' rx='3.5'/><rect x='548' y='104' width='7' height='96' rx='3.5'/><rect x='562' y='146' width='7' height='54' rx='3.5'/><rect x='576' y='136' width='7' height='64' rx='3.5'/><rect x='590' y='111' width='7' height='89' rx='3.5'/><rect x='604' y='61' width='7' height='139' rx='3.5'/><rect x='618' y='42' width='7' height='158' rx='3.5'/><rect x='632' y='17' width='7' height='183' rx='3.5'/><rect x='646' y='9' width='7' height='191' rx='3.5'/><rect x='660' y='35' width='7' height='165' rx='3.5'/><rect x='674' y='60' width='7' height='140' rx='3.5'/><rect x='688' y='80' width='7' height='120' rx='3.5'/><rect x='702' y='122' width='7' height='78' rx='3.5'/><rect x='716' y='135' width='7' height='65' rx='3.5'/><rect x='730' y='105' width='7' height='95' rx='3.5'/><rect x='744' y='60' width='7' height='140' rx='3.5'/><rect x='758' y='39' width='7' height='161' rx='3.5'/><rect x='772' y='8' width='7' height='192' rx='3.5'/><rect x='786' y='1' width='7' height='199' rx='3.5'/><rect x='800' y='32' width='7' height='168' rx='3.5'/><rect x='814' y='41' width='7' height='159' rx='3.5'/><rect x='828' y='93' width='7' height='107' rx='3.5'/><rect x='842' y='117' width='7' height='83' rx='3.5'/><rect x='856' y='156' width='7' height='44' rx='3.5'/><rect x='870' y='106' width='7' height='94' rx='3.5'/><rect x='884' y='66' width='7' height='134' rx='3.5'/><rect x='898' y='46' width='7' height='154' rx='3.5'/><rect x='912' y='37' width='7' height='163' rx='3.5'/><rect x='926' y='25' width='7' height='175' rx='3.5'/><rect x='940' y='51' width='7' height='149' rx='3.5'/><rect x='954' y='68' width='7' height='132' rx='3.5'/><rect x='968' y='92' width='7' height='108' rx='3.5'/></g></svg>") center bottom / 100% 100% no-repeat;
  opacity: .8; -webkit-mask-image: linear-gradient(to top, #000 30%, transparent);
  mask-image: linear-gradient(to top, #000 30%, transparent);
}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"], [data-testid="stHeader"], [data-testid="stDecoration"], .stAppToolbar,
#MainMenu, footer, .stDeployButton, .stAppDeployButton, [data-testid="stStatusWidget"],
[data-testid="manage-app-button"], [class*="viewerBadge"], [class*="_profileContainer"],
a[href*="streamlit.io"], button[title="View fullscreen"] { display: none !important; }
.block-container { max-width: 900px; padding: 1rem 1rem 3rem; }
.stMarkdown p, .stMarkdown li { unicode-bidi: plaintext; }

.deco { position: fixed; inset: 0; pointer-events: none; z-index: -1; }
.deco svg { position: absolute; filter: drop-shadow(0 8px 10px rgba(80,115,180,.28)); }

.brand { text-align: center; margin-bottom: .1rem; }

.wordmark {
  direction: ltr; display: flex; width: 100%; align-items: center; justify-content: center;
  font-family: 'Montserrat', 'IBM Plex Sans Arabic', sans-serif; font-weight: 800;
  font-size: clamp(2.7rem, 13.5vw, 5.4rem); line-height: 1; letter-spacing: .1em; color: #2f4a82;
  margin-top: .2rem;
}
.wordmark { gap: .16em; filter: drop-shadow(0 8px 12px rgba(63,94,155,.25)); margin-top: 1rem; }
.wordmark .lt { height: .92em; width: auto; flex: none; }
.wordmark .wv { flex: 1 1 0; min-width: 24px; max-width: 160px; height: .7em; }
.brand { padding: 0 .4rem; }
.wordmark .q-drop { height: 1.02em; width: .9em; transform: translateY(.06em); }
.eq { transform-box: fill-box; transform-origin: center; animation: nq-eq 2.4s ease-in-out infinite; }
@keyframes nq-eq { 50% { transform: scaleY(.86); } }
.deco svg { animation: nq-float 8s ease-in-out infinite; }
.deco svg:nth-child(even) { animation-duration: 10s; animation-delay: -3s; }
@keyframes nq-float { 50% { transform: translateY(-16px); } }
.hero h1 { background: linear-gradient(90deg, #2f4a82, #5b7fcf 55%, #7b6fd6); -webkit-background-clip: text; background-clip: text; color: transparent; }
.feats { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin: 1.3rem 0 .2rem; }
.feat { padding: .9rem .5rem; border-radius: 20px; background: rgba(255,255,255,.55); border: 1px solid rgba(255,255,255,.95);
  box-shadow: 0 10px 26px rgba(80,105,165,.1); backdrop-filter: blur(14px); transition: transform .25s; }
.feat:hover { transform: translateY(-4px); }
.feat i { font-style: normal; font-size: 1.5rem; display: block; }
.feat b { display: block; color: #2f4a82; font-size: .95rem; margin-top: .2rem; }
.feat small { color: #7183a6; font-size: .75rem; display: block; margin-top: .15rem; line-height: 1.4; }
.stButton > button[kind="primary"]::after { content: ""; }
.orn { display: flex; align-items: center; justify-content: center; gap: .8rem; max-width: 460px; margin: .7rem auto .2rem; }
.orn .ln, .sub::before, .sub::after {
  flex: 1; height: 1px; min-width: 22px; content: "";
  background: linear-gradient(90deg, transparent, rgba(111,143,201,.6), transparent);
}
.orn .ln { display: block; }
.hero { text-align: center; padding: .3rem 0 .9rem; }
.hero h1 { color: #2f4a82; font-size: clamp(1.4rem, 3.4vw, 2.05rem); font-weight: 700; margin: .3rem 0 0; padding: 0; }
.sub { display: flex; align-items: center; gap: .9rem; margin-top: .5rem; }
.sub span { color: #65799f; font-size: 1.05rem; }

.st-key-upload_card:hover { border-color: rgba(82,111,174,.95); box-shadow: 0 26px 56px rgba(69,91,145,.2); }
.st-key-upload_card { transition: box-shadow .3s, border-color .3s;
  border: 1.6px dashed rgba(103,139,204,.7); border-radius: 32px;
  padding: 1.5rem 1.2rem 1.2rem; margin: .4rem 0 1rem;
  background: linear-gradient(135deg, rgba(255,255,255,.58), rgba(222,232,255,.45));
  box-shadow: 0 20px 46px rgba(69,91,145,.13), inset 0 1px 0 rgba(255,255,255,.9);
  backdrop-filter: blur(16px) saturate(1.2);
}
.up-head { text-align: center; }
.up-head h2 { color: #2f4a82; font-size: 1.5rem; font-weight: 700; margin: .3rem 0 .1rem; padding: 0; }
.up-head p { color: #7183a6; margin: .2rem 0 .5rem; }
.pill {
  display: inline-flex; align-items: center; gap: .35rem; padding: .25rem .85rem; margin: .25rem .2rem .9rem;
  border-radius: 99px; color: #425f99; background: rgba(206,219,249,.7);
  border: 1px solid rgba(111,143,201,.28); font-size: .85rem; font-weight: 500;
}
.limit-note { color: #8191b0; font-size: .8rem; text-align: center; margin-top: .6rem; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
  border-radius: 18px; background: rgba(255,255,255,.85); border: 1px solid rgba(103,139,204,.45);
}

div[data-testid="stTextInput"] input {
  border-radius: 14px; border-color: rgba(117,145,195,.38); background: rgba(255,255,255,.85);
}
.file-chip {
  background: rgba(255,255,255,.78); border: 1px solid rgba(130,155,205,.3);
  border-radius: 16px; padding: .7rem 1rem; margin: .4rem 0 .8rem; color: #35508a; font-size: .95rem;
  unicode-bidi: plaintext;
}
.file-chip .ok { color: #287a68; font-weight: 700; display: block; margin-bottom: .15rem; }
.stButton > button[kind="primary"] {
  width: 100%; border: 0; border-radius: 16px; min-height: 3.1rem;
  color: #fff; font-weight: 700; font-size: 1.05rem;
  background: linear-gradient(100deg, #526fae, #6f9bcf);
  box-shadow: 0 8px 20px rgba(75,105,166,.25);
}
.stButton > button[kind="primary"]:hover { border: 0; color: #fff; filter: brightness(1.06); }
.stButton > button:disabled { opacity: .5; }

.status-card, .stat {
  border: 1px solid rgba(255,255,255,.9); background: rgba(255,255,255,.58);
  backdrop-filter: blur(18px) saturate(1.2);
  box-shadow: 0 18px 40px rgba(90,110,170,.14), inset 0 1px 0 rgba(255,255,255,.9);
}
.status-card { border-radius: 28px; padding: 1.1rem 1.2rem; margin: 1rem 0; display: flex; align-items: center; gap: 1rem; }
.st-main { flex: 1; min-width: 0; }
.st-drop { position: relative; flex: none; width: 92px; height: 123px; }
.st-drop svg { position: absolute; inset: 0; width: 100%; height: 100%; filter: drop-shadow(0 8px 10px rgba(80,115,180,.3)); }
.st-drop b { position: absolute; left: 0; right: 0; top: 56%; text-align: center; color: #1f3563; font-size: 1.05rem; font-weight: 700; text-shadow: 0 1px 2px rgba(255,255,255,.9); direction: ltr; }
.status-title { color: #2f4a82; font-weight: 700; font-size: 1.05rem; display: flex; align-items: center; gap: .6rem; }
.spinner {
  width: 16px; height: 16px; border-radius: 50%; border: 3px solid #cddbf6; border-top-color: #5b82c4;
  animation: nq-spin 1s linear infinite; display: inline-block;
}
@keyframes nq-spin { to { transform: rotate(360deg); } }
.pbar { height: 14px; border-radius: 99px; background: rgba(200,214,243,.6); overflow: hidden; margin-top: .9rem;
  box-shadow: inset 0 1px 3px rgba(60,85,140,.18); direction: ltr; }
.pfill { height: 100%; border-radius: 99px; transition: width 1.6s ease;
  background: linear-gradient(90deg, #7ea7e6, #5b82c4, #8d7fe0); background-size: 200% 100%; animation: nq-flow 2.4s linear infinite; }
@keyframes nq-flow { to { background-position: -200% 0; } }
.ptxt { display: flex; justify-content: space-between; direction: ltr; color: #4a6aa8; font-size: .82rem; font-weight: 600; margin-top: .3rem; }
.steps { display: flex; justify-content: space-around; gap: .4rem; margin-top: .9rem; }
.step { text-align: center; color: #7788a9; font-size: .82rem; flex: 1; }
.step-icon {
  width: 40px; height: 40px; border-radius: 50%; margin: 0 auto .35rem;
  display: flex; align-items: center; justify-content: center;
  background: #eaf0ff; border: 1px solid #c8d6f3; color: #496ba9; font-size: 1.05rem;
}
.step.active { color: #2f4a82; font-weight: 600; }
.step.active .step-icon { background: #d9e8ff; border: 2px solid #7296d0; animation: nq-pulse 1.4s ease-in-out infinite; }
.step.done .step-icon { background: #dcefe9; color: #287a68; border-color: #a7d1c4; font-weight: 700; }
@keyframes nq-pulse { 50% { box-shadow: 0 0 0 7px rgba(114,150,208,.18); } }
.status-note { color: #7788a9; font-size: .8rem; text-align: center; margin-top: .8rem; }
.status-log { color: #94a1bd; font-size: .72rem; text-align: center; margin-top: .35rem; direction: ltr; word-break: break-word; }

.section-title { color: #2f4a82; font-size: 1.35rem; font-weight: 700; margin: 1.4rem 0 .6rem; }
.res-file { color: #6a7da3; font-size: .85rem; margin-bottom: .4rem; unicode-bidi: plaintext; }
.stats { display: flex; gap: .7rem; margin: .4rem 0 1rem; }
.stat { flex: 1; text-align: center; padding: .9rem .4rem; border-radius: 22px; }
.stat b { display: block; color: #2f4a82; font-size: 1.5rem; font-weight: 700; }
.stat span { color: #6a7da3; font-size: .82rem; }
[data-testid="stExpander"] {
  border: 1px solid rgba(255,255,255,.95); border-radius: 18px;
  background: rgba(255,255,255,.62); box-shadow: 0 8px 22px rgba(69,91,145,.07);
}
[data-testid="stExpander"] details { border: 0; background: transparent; }
.q-row {
  background: rgba(255,255,255,.66); border-radius: 16px; padding: .65rem 1rem; margin: .4rem 0;
  border: 1px solid rgba(255,255,255,.95); unicode-bidi: plaintext;
}
.q-time { color: #4a6aa8; font-weight: 700; margin-left: .7rem; }
.foot { text-align: center; margin-top: 1.6rem; }
.foot svg { display: block; margin: 0 auto; }
.small-note { color: #7788a9; font-size: .85rem; text-align: center; margin-top: .3rem; }
</style>
"""

HEADER = (
    f'{build_deco()}<div class="brand"><div class="wordmark">'
    f'{wave_svg("l")}{letter_svg("N")}{letter_svg("A")}{letter_svg("Q")}{letter_svg("I")}{wave_svg("r")}</div></div>'
    f'<div class="hero"><div class="orn"><span class="ln"></span>{drop_svg(22)}<span class="ln"></span></div>'
    '<h1>مساعدك الذكي لتفريغ المحاضرات وتلخيصها</h1>'
    '</div>'
)

UPLOAD_HEAD = (
    f'<div class="up-head">{CLOUD_ICON}<h2>ارفع تسجيلك الصوتي هنا</h2>'
    '<p>اختر الملف من جهازك أو اسحبه وأفلته في هذه المنطقة</p>'
    f'<span class="pill">♫ MP3</span><span class="pill">{WAVE_ICON} WAV</span>'
    '<span class="pill">♫ M4A</span></div>'
)
UPLOAD_FOOT = (
    f'<div class="limit-note">الحد الأقصى {MAX_MB} ميجابايت و{MAX_MINUTES} دقيقة<br>'
    f'<span style="direction:ltr;unicode-bidi:isolate">{FORMATS_TEXT}</span></div>'
)
FOOTER = ""


def job_percent(job):
    """نسبة تقديرية (Gemini لا يُرجع تقدماً حقيقياً): بداية سريعة ثم زحف ناعم لا يتوقف عند 90."""
    if job["status"] != "running":
        return 100
    elapsed = time.time() - job["created"]
    if job["stage"] == "preparing":
        return min(10, int(elapsed * 3))
    expected = min(150.0, max(20.0, 15 + (job.get("duration") or 300) * 0.06))
    fast = 70 * (1 - math.exp(-2.2 * elapsed / expected))
    crawl = 19 * (1 - math.exp(-max(0.0, elapsed - expected) / (3 * expected)))
    return min(99, int(10 + fast + crawl))


def fill_drop(percent):
    """قطرة كبيرة تمتلئ بالماء بحسب النسبة."""
    level = 76 - 70 * percent / 100
    path = "M30 4C30 4 6 34 6 52a24 24 0 0 0 48 0C54 34 30 4 30 4Z"
    return (
        '<svg viewBox="0 0 60 80" xmlns="http://www.w3.org/2000/svg"><defs>'
        f'<clipPath id="fc"><path d="{path}"/></clipPath>'
        '<linearGradient id="fw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8fb4ec"/>'
        '<stop offset="1" stop-color="#4f73b8"/></linearGradient></defs>'
        f'<path d="{path}" fill="#eef4ff" stroke="#ffffff" stroke-width="1.5"/>'
        f'<g clip-path="url(#fc)"><rect x="0" y="{level:.1f}" width="60" height="80" fill="url(#fw)"/>'
        f'<path d="M0 {level:.1f}q7.5-5 15 0t15 0 15 0 15 0" fill="none" stroke="#fff" stroke-opacity=".7" stroke-width="1.6"/></g>'
        f'<path d="{path}" fill="none" stroke="#6f93cf" stroke-opacity=".8" stroke-width="1.8"/>'
        '<ellipse cx="21" cy="46" rx="3.6" ry="9" fill="#fff" fill-opacity=".7" transform="rotate(16 21 46)"/></svg>'
    )


def steps_html(active, percent=0, last_log=""):
    labels = [("🎧", "تجهيز التسجيل"), ("✨", "تحليل وتلخيص"), ("📝", "عرض النتائج")]
    items = []
    for i, (icon, label) in enumerate(labels):
        cls = "done" if i < active else ("active" if i == active else "")
        mark = "✓" if i < active else icon
        items.append(f'<div class="step {cls}"><div class="step-icon">{mark}</div>{label}</div>')
    note = (
        "نوشك على الانتهاء... قد يتأخر قليلاً عند ازدحام الخدمة."
        if percent >= 90
        else "النسبة تقديرية حسب طول التسجيل. يمكنك تحديث الصفحة دون أن تضيع النتيجة."
    )
    log = ""
    return (
        '<div class="status-card"><div class="st-main">'
        '<div class="status-title"><span class="spinner"></span>جاري معالجة المحاضرة...</div>'
        f'<div class="pbar"><div class="pfill" style="width:{percent}%"></div></div>'
        f'<div class="ptxt"><span>{percent}%</span><span>{100 - percent}% متبقٍ</span></div>'
        f'<div class="steps">{"".join(items)}</div>'
        f'<div class="status-note">{note}</div>{log}</div>'
        f'<div class="st-drop">{fill_drop(percent)}<b>{percent}%</b></div></div>'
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
        JOBS, client, audio_file.getvalue(), audio_file.name, suffix, subject, info["duration"]
    )
    st.query_params["job"] = job_id  # الرقم في الرابط يعيد النتيجة بعد التحديث
    job = JOBS[job_id]

if job:
    if job["status"] == "running":
        job_status_panel(job["id"])
    else:
        show_results(job["id"])

