"""NAQI: تحويل تسجيل المحاضرة إلى مقاطع منظّمة وملخّصة."""
import html
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

# ---------------- إعدادات التطبيق ----------------
MODEL = os.environ.get("NAQI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.environ.get("NAQI_FALLBACK_MODEL", "gemini-3.6-flash")
MAX_MB = 25
MAX_MINUTES = 60
MAX_RETRIES = 3
TIMEOUT_MS = 90_000      # مهلة كل طلب إلى Gemini (بالملي ثانية) حتى لا يعلق للأبد
JOB_DEADLINE_S = 270     # أقصى زمن كلي للمعالجة قبل إظهار الخطأ
JOB_TTL_S = 2 * 3600     # مدة بقاء النتيجة في ذاكرة الخادم
MAX_JOBS = 6
INLINE_LIMIT_MB = 18     # أقل من هذا الحجم يُرسل مباشرة بلا خطوة رفع منفصلة (أسرع)
ALLOWED = ["mp3", "m4a", "wav"]
MIME = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav"}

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
- Aim for segments of roughly 1 to 8 minutes, at most 20 segments.
- Use only what is said in the audio. Never invent facts.
- Times are integer seconds from the start of the audio. start < end.
- Summary: at most 2 short Arabic sentences, plain Modern Standard Arabic.
- If you are unsure, set "relevant" to true and lower "confidence".
- Keep English technical terms in English letters (e.g. Machine Learning).
- If the audio is noisy, still do your best and lower "confidence". Never refuse.
- Also list every question asked to the class (by students or the lecturer) with its time.
FORMAT: return ONLY valid JSON, no extra text:
{{"segments": [{{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "summary": "..."}}],
 "questions": [{{"time": 120, "text": "..."}}]}}
"""


# ---------------- أدوات مساعدة ----------------
def fmt(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def get_audio_duration(audio_bytes, filename):
    """قراءة مدة ملف MP3/M4A/WAV بواسطة Mutagen."""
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

        model = MODEL
        low_thinking = hasattr(types, "ThinkingConfig")
        last_error = ""
        attempts = 0
        started = time.time()
        log(f"بدأ التحليل بالنموذج {model}")
        while True:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[prompt, audio_part],
                    config=make_config(low_thinking),
                )
                segments, questions = validate(json.loads(response.text or ""), max_seconds)
                stage("complete")
                return {"status": "ok", "segments": segments, "questions": questions}
            except Exception as error:
                last_error = str(error)
                log(f"{model}: {last_error[:160]}")
                if low_thinking and "thinking" in last_error.lower():
                    low_thinking = False  # النموذج لا يدعم الإعداد: أعد المحاولة بدونه
                    continue
                attempts += 1
                if attempts > MAX_RETRIES or time.time() - started > JOB_DEADLINE_S:
                    break
                missing = "404" in last_error or "not found" in last_error.lower()
                if model != FALLBACK_MODEL and (attempts >= 2 or missing):
                    model = FALLBACK_MODEL  # تحويل تلقائي إلى نموذج بديل
                    log(f"التحويل إلى النموذج البديل {model}")
                    continue
                if is_temporary_api_error(error):
                    time.sleep(min(2 ** attempts, 8))
                elif not isinstance(error, ValueError):
                    break  # خطأ غير مؤقت وغير متعلق بصيغة الرد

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


# ---------------- التصميم ----------------
def build_logo():
    heights = [10, 20, 32, 44, 52, 44, 32, 20, 10]
    bars = "".join(
        f'<rect x="{30 + 7 * i}" y="{82 - h / 2:g}" width="4" height="{h}" rx="2" fill="#3f5e9b"/>'
        for i, h in enumerate(heights)
    )
    return (
        '<svg viewBox="0 0 120 140" width="88" height="103" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="nqg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#f1f7ff"/><stop offset="1" stop-color="#8fb4e8"/>'
        '</linearGradient></defs>'
        '<path d="M8 112Q34 102 60 114Q86 102 112 112L112 124Q86 114 60 128Q34 114 8 124Z" '
        'fill="#b9cdf0" stroke="#6f93cf" stroke-width="2" stroke-linejoin="round"/>'
        '<path d="M60 8C60 8 20 52 20 82a40 40 0 0 0 80 0C100 52 60 8 60 8Z" '
        'fill="url(#nqg)" stroke="#6f93cf" stroke-width="2.5"/>'
        f'{bars}</svg>'
    )


# حرف Q على شكل قطرة ماء بذيل صغير
Q_DROP = (
    '<svg class="q-drop" viewBox="0 0 64 74" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="qg" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#eef5ff"/><stop offset="1" stop-color="#6f9bd6"/></linearGradient></defs>'
    '<path d="M32 3C32 3 9 30 9 46a23 23 0 0 0 46 0C55 30 32 3 32 3Z" '
    'fill="url(#qg)" stroke="#2f4a82" stroke-width="5" stroke-linejoin="round"/>'
    '<path d="M41 57L57 71" stroke="#2f4a82" stroke-width="7" stroke-linecap="round"/>'
    '<ellipse cx="24" cy="40" rx="5" ry="9" fill="#fff" fill-opacity=".75" transform="rotate(20 24 40)"/></svg>'
)

CLOUD_ICON = (
    '<svg viewBox="0 0 64 48" width="76" height="57" fill="none" stroke="#4a63a0" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M20 38h-2a10 10 0 0 1-1.6-19.9A15 15 0 0 1 45.5 15 11.5 11.5 0 0 1 46 38h-2"/>'
    '<path d="M32 42V22M25 29l7-7 7 7"/></svg>'
)
WAVE_ICON = (
    '<svg viewBox="0 0 20 14" width="16" height="12" fill="#425f99">'
    '<rect x="1" y="4" width="2.5" height="6" rx="1"/><rect x="5.5" y="1" width="2.5" height="12" rx="1"/>'
    '<rect x="10" y="3" width="2.5" height="8" rx="1"/><rect x="14.5" y="5" width="2.5" height="4" rx="1"/></svg>'
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Montserrat:wght@700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans Arabic', sans-serif; }
.stApp {
  direction: rtl; text-align: right; color: #243b68; isolation: isolate;
  background:
    radial-gradient(ellipse at 8% 6%, rgba(196,212,255,.7), transparent 36%),
    radial-gradient(ellipse at 94% 32%, rgba(214,200,245,.5), transparent 34%),
    radial-gradient(ellipse at 86% 94%, rgba(190,225,243,.6), transparent 38%),
    linear-gradient(135deg, #f8f7ff 0%, #edf0ff 52%, #e6f1fb 100%);
}
.stApp::before {
  content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1000 1000' preserveAspectRatio='none'><path d='M0 640C200 560 360 760 560 690S860 560 1000 620V1000H0Z' fill='white' fill-opacity='.38'/><path d='M0 700C220 640 380 820 600 760S880 660 1000 700' fill='none' stroke='white' stroke-opacity='.8' stroke-width='3'/><path d='M0 220C180 150 330 300 540 230S860 130 1000 200' fill='none' stroke='white' stroke-opacity='.55' stroke-width='2.5'/><path d='M0 330C200 270 340 420 560 350S860 250 1000 310' fill='none' stroke='white' stroke-opacity='.4' stroke-width='2'/></svg>") center / cover no-repeat;
}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"], [data-testid="stHeader"], [data-testid="stDecoration"], .stAppToolbar,
#MainMenu, footer, .stDeployButton { display: none !important; }
.block-container { max-width: 900px; padding: 1rem 1rem 3rem; }
.stMarkdown p, .stMarkdown li { unicode-bidi: plaintext; }

.deco { position: fixed; inset: 0; pointer-events: none; z-index: -1; }
.deco i {
  position: absolute; width: var(--s); height: var(--s); border-radius: 0 50% 50% 50%;
  transform: rotate(45deg); opacity: .92;
  background: radial-gradient(circle at 30% 30%, #fff 0, #e6f0ff 26%, #a9c7f0 68%, #86aee2 100%);
  box-shadow: 0 6px 14px rgba(80,115,180,.25), inset -3px -3px 6px rgba(255,255,255,.7);
}

.brand { text-align: center; margin-bottom: .1rem; }
.brand svg.logo-mark { filter: drop-shadow(0 8px 14px rgba(80,115,180,.25)); }
.wordmark {
  direction: ltr; display: inline-flex; align-items: center; justify-content: center;
  font-family: 'Montserrat', 'IBM Plex Sans Arabic', sans-serif; font-weight: 800;
  font-size: clamp(2.5rem, 11vw, 3.6rem); line-height: 1; letter-spacing: .1em; color: #2f4a82;
  margin-top: .2rem;
}
.wordmark .q-drop { height: .98em; width: .86em; margin: 0 .06em 0 .02em; transform: translateY(.06em); }
.hero { text-align: center; padding: .8rem 0 .9rem; }
.hero h1 { color: #2f4a82; font-size: clamp(1.4rem, 3.4vw, 2.05rem); font-weight: 700; margin: 0; padding: 0; }
.hero p { color: #65799f; font-size: 1.05rem; margin: .45rem 0 0; }

.st-key-upload_card {
  border: 1.6px dashed rgba(103,139,204,.7); border-radius: 32px;
  padding: 1.5rem 1.2rem 1.2rem; margin: .4rem 0 1rem; gap: 0 !important;
  background: linear-gradient(135deg, rgba(255,255,255,.7), rgba(226,235,255,.55));
  box-shadow: 0 18px 42px rgba(69,91,145,.12), inset 0 1px 0 rgba(255,255,255,.9);
  backdrop-filter: blur(14px);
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
/* منطقة الرفع تُرسم كزر عربي، وكل ما بداخلها شفاف لكنه يبقى قابلاً للنقر */
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
  position: relative; display: block; height: 58px; min-height: 58px; padding: 0; overflow: hidden;
  border-radius: 18px; border: 1px solid rgba(103,139,204,.55); background: rgba(255,255,255,.92);
  box-shadow: 0 6px 16px rgba(75,105,166,.12);
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] > * { opacity: 0; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"]::after {
  content: "⬆  اختيار ملف صوتي"; position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; pointer-events: none; color: #3f5e9b; font-weight: 700; font-size: 1.05rem;
  font-family: 'IBM Plex Sans Arabic', sans-serif; white-space: nowrap;
}
.st-key-upload_card [data-testid="stFileUploaderFile"],
.st-key-upload_card [data-testid="stFileUploaderDeleteBtn"] { display: none !important; }

div[data-testid="stTextInput"] input {
  border-radius: 14px; border-color: rgba(117,145,195,.38); background: rgba(255,255,255,.85);
}
.file-chip {
  background: rgba(255,255,255,.8); border: 1px solid rgba(130,155,205,.3);
  border-radius: 16px; padding: .7rem 1rem; margin: .4rem 0 .8rem; color: #35508a; font-size: .95rem;
  unicode-bidi: plaintext;
}
.stButton > button[kind="primary"] {
  width: 100%; border: 0; border-radius: 16px; min-height: 3.1rem;
  color: #fff; font-weight: 700; font-size: 1.05rem;
  background: linear-gradient(100deg, #526fae, #6f9bcf);
  box-shadow: 0 8px 20px rgba(75,105,166,.25);
}
.stButton > button[kind="primary"]:hover { border: 0; color: #fff; filter: brightness(1.06); }
.stButton > button:disabled { opacity: .5; }

.status-card {
  border: 1px solid rgba(255,255,255,.95); border-radius: 26px; padding: 1.2rem 1.3rem; margin: 1rem 0;
  background: rgba(255,255,255,.72); backdrop-filter: blur(12px); box-shadow: 0 14px 36px rgba(69,91,145,.12);
}
.status-title { color: #2f4a82; font-weight: 700; font-size: 1.1rem; display: flex; align-items: center; gap: .6rem; }
.spinner {
  width: 18px; height: 18px; border-radius: 50%; border: 3px solid #cddbf6; border-top-color: #5b82c4;
  animation: nq-spin 1s linear infinite; display: inline-block;
}
@keyframes nq-spin { to { transform: rotate(360deg); } }
.steps { display: flex; justify-content: space-around; gap: .5rem; margin-top: 1rem; }
.step { text-align: center; color: #7788a9; font-size: .9rem; flex: 1; }
.step-icon {
  width: 44px; height: 44px; border-radius: 50%; margin: 0 auto .4rem;
  display: flex; align-items: center; justify-content: center;
  background: #eaf0ff; border: 1px solid #c8d6f3; color: #496ba9; font-size: 1.15rem;
}
.step.active { color: #2f4a82; font-weight: 600; }
.step.active .step-icon { background: #d9e8ff; border: 2px solid #7296d0; animation: nq-pulse 1.4s ease-in-out infinite; }
.step.done .step-icon { background: #dcefe9; color: #287a68; border-color: #a7d1c4; font-weight: 700; }
@keyframes nq-pulse { 50% { box-shadow: 0 0 0 7px rgba(114,150,208,.18); } }
.status-note { color: #7788a9; font-size: .85rem; text-align: center; margin-top: .9rem; }
.status-log { color: #94a1bd; font-size: .75rem; text-align: center; margin-top: .4rem; direction: ltr; word-break: break-word; }

.section-title { color: #2f4a82; font-size: 1.35rem; font-weight: 700; margin: 1.4rem 0 .6rem; }
.res-file { color: #6a7da3; font-size: .85rem; margin-bottom: .4rem; unicode-bidi: plaintext; }
.stats { display: flex; gap: .7rem; margin: .4rem 0 1rem; }
.stat {
  flex: 1; text-align: center; padding: .9rem .4rem; border-radius: 20px;
  background: rgba(255,255,255,.74); border: 1px solid rgba(255,255,255,.95);
  backdrop-filter: blur(10px); box-shadow: 0 10px 26px rgba(69,91,145,.09);
}
.stat b { display: block; color: #2f4a82; font-size: 1.5rem; font-weight: 700; }
.stat span { color: #6a7da3; font-size: .82rem; }
[data-testid="stExpander"] {
  border: 1px solid rgba(255,255,255,.95); border-radius: 18px;
  background: rgba(255,255,255,.7); box-shadow: 0 8px 22px rgba(69,91,145,.07);
}
[data-testid="stExpander"] details { border: 0; background: transparent; }
.q-row {
  background: rgba(255,255,255,.72); border-radius: 16px; padding: .65rem 1rem; margin: .4rem 0;
  border: 1px solid rgba(255,255,255,.95); unicode-bidi: plaintext;
}
.q-time { color: #4a6aa8; font-weight: 700; margin-left: .7rem; }
.small-note { color: #7788a9; font-size: .85rem; text-align: center; margin-top: 1.4rem; }
</style>
"""

DECO = (
    '<div class="deco">'
    '<i style="top:12%;right:6%;--s:26px"></i><i style="top:27%;left:4%;--s:20px"></i>'
    '<i style="top:55%;right:3%;--s:30px"></i><i style="top:70%;left:6%;--s:24px"></i>'
    '<i style="top:90%;right:14%;--s:18px"></i></div>'
)

HEADER = (
    f'{DECO}<div class="brand">{build_logo().replace("<svg ", "<svg class=\"logo-mark\" ", 1)}'
    f'<div><div class="wordmark"><span>N</span><span>A</span>{Q_DROP}<span>I</span></div></div></div>'
    '<div class="hero"><h1>مساعدك الذكي لتفريغ المحاضرات وتلخيصها</h1>'
    '<p>حوّل تسجيلك الصوتي إلى ملخص منظم ومفهوم بسهولة</p></div>'
)

UPLOAD_HEAD = (
    f'<div class="up-head">{CLOUD_ICON}<h2>ارفع تسجيلك الصوتي هنا</h2>'
    '<p>اختر الملف من جهازك أو اسحبه وأفلته في هذه المنطقة</p>'
    f'<span class="pill">♫ MP3</span><span class="pill">{WAVE_ICON} WAV</span>'
    '<span class="pill">♫ M4A</span></div>'
)
UPLOAD_FOOT = f'<div class="limit-note">الحد الأقصى {MAX_MB} ميجابايت و{MAX_MINUTES} دقيقة</div>'


def steps_html(active, elapsed=0, last_log=""):
    labels = [("🎧", "تجهيز التسجيل"), ("✨", "تحليل وتلخيص بواسطة Gemini"), ("📝", "عرض النتائج")]
    items = []
    for i, (icon, label) in enumerate(labels):
        cls = "done" if i < active else ("active" if i == active else "")
        mark = "✓" if i < active else icon
        items.append(f'<div class="step {cls}"><div class="step-icon">{mark}</div>{label}</div>')
    note = f"مضى {fmt(elapsed)}. قد تستغرق المعالجة دقيقة أو أكثر حسب طول التسجيل، ويمكنك تحديث الصفحة دون أن تضيع."
    log = f'<div class="status-log">{html.escape(last_log)}</div>' if last_log else ""
    return (
        '<div class="status-card"><div class="status-title"><span class="spinner"></span>'
        'جاري معالجة المحاضرة...</div>'
        f'<div class="steps">{"".join(items)}</div>'
        f'<div class="status-note">{note}</div>{log}</div>'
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
        steps_html(active, int(time.time() - job["created"]), last_log), unsafe_allow_html=True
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
    audio_file = st.file_uploader(
        "اختيار التسجيل الصوتي", type=ALLOWED, label_visibility="collapsed"
    )
    st.markdown(UPLOAD_FOOT, unsafe_allow_html=True)

subject = st.text_input(
    "اسم المادة (اختياري)", placeholder="مثال: مقدمة في الذكاء الاصطناعي"
)

ready = False
info = None
if audio_file:
    info = current_file_info(audio_file)
    duration_label = fmt(info["duration"]) if info["duration"] else "غير معروفة"
    st.markdown(
        f'<div class="file-chip">🎵 <b>{html.escape(info["name"])}</b> · '
        f'{info["size_mb"]:.1f} MB · {duration_label}</div>',
        unsafe_allow_html=True,
    )
    if info["size_mb"] > MAX_MB:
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
    suffix = Path(audio_file.name).suffix.lower() or ".mp3"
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

st.markdown(
    '<div class="small-note">NAQI · من التسجيل الطويل إلى ما يهمّك فقط 💧</div>',
    unsafe_allow_html=True,
)
