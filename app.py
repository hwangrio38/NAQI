"""NAQI: تحويل تسجيل المحاضرة إلى مقاطع منظّمة وملخّصة."""
import base64
import html
import json
import math
import os
import random
import re
import tempfile
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import streamlit as st

# ---------------- إعدادات التطبيق ----------------
MODELS = list(dict.fromkeys(m for m in (
    os.environ.get("NAQI_MODEL", "gemini-3.8-flash"),
    os.environ.get("NAQI_FALLBACK_MODEL", "gemini-3.6-flash"),
    os.environ.get("NAQI_FALLBACK_MODEL_2", "gemini-3.5-flash"),
    os.environ.get("NAQI_FALLBACK_MODEL_3", "gemini-3.5-flash-lite"),
) if m))
MAX_RPM = int(os.environ.get("NAQI_RPM", "10"))  # طلبات في الدقيقة لكل مفتاح؛ ارفعه إذا فعّلت الخطة المدفوعة
MAX_MB = 100
MAX_MINUTES = 180
MAX_RETRIES = 7
TIMEOUT_MS = 200_000      # مهلة كل طلب إلى Gemini (بالملي ثانية) حتى لا يعلق للأبد
JOB_DEADLINE_S = 300     # أقصى انتظار للمحاولة الأولى (ليس الزمن المعتاد)
RETRY_DEADLINE_S = 180   # أقصى انتظار لإعادة تحليل الأجزاء التي فشلت
CHUNK_S = 360            # طول كل جزء يُحلَّل بالتوازي (6 دقائق): أجزاء أقصر = تفريغ أكمل
MAX_PARALLEL = 6         # أقصى عدد أجزاء تُرسل معاً
MAX_ATTEMPTS = 8         # محاولات كل جزء قبل اعتباره فاشلاً
MAX_REQUESTS_AT_ONCE = 8 # أقصى طلبات متزامنة إلى Gemini من كل المستخدمين معاً     # أقصى زمن كلي للمعالجة قبل إظهار الخطأ
JOB_TTL_S = 2 * 3600     # مدة بقاء النتيجة في ذاكرة الخادم
MAX_JOBS = 30
MAX_FILES = 8              # أقصى عدد ملفات في الرفع الواحد
MAX_TOTAL_MB = 300        # أقصى مجموع حجم الملفات معاً (لحماية ذاكرة الخادم)
MAX_ACTIVE_JOBS = 4       # تحليلات تعمل معاً؛ الباقي ينتظر دوره تلقائياً بلا أخطاء
INLINE_LIMIT_MB = 18     # أقل من هذا الحجم يُرسل مباشرة بلا خطوة رفع منفصلة (أسرع)
MIME = {
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac",
}
FORMATS_TEXT = "MP3 · WAV · M4A · AAC · OGG · OPUS · FLAC"

PROMPT = """
ROLE: You are an expert teaching assistant for Arabic-speaking university students.
CONTEXT: The audio is a university lecture recorded by a student. The lecturer speaks an Arabic
dialect, often mixed with English terms. Subject: "{subject}". Audio length: {length}.
TASK: Split the audio into topic segments. For each segment decide if it is RELEVANT (explanation,
definition, example, exam hint, assignment) or SIDE-TALK (jokes, attendance, small talk, unrelated
stories, logistics). Give every segment a short main heading ("title", 3 to 8 Arabic words). For RELEVANT
segments also write "transcript". Also list the questions asked during the lecture, with their answers.
TRANSCRIPT: a COMPLETE and DETAILED written record of everything the lecturer taught in that segment, in
Modern Standard Arabic (fusha) only. You understand the dialect, but never write dialect words. This is NOT a
summary and NOT a list of key points: write out every piece of information, explanation, reason, definition,
example, number, name, comparison and exam hint that was said, sentence by sentence, in the lecturer's order.
Drop only filler words and exact repetition. A typical 3-minute segment needs a long transcript
(roughly 300 to 600 Arabic words). A short transcript for a long teaching segment is a mistake.
Organise it with Markdown:
- A new concept or term: a definition line written as "**التعريف:** ...".
- A difference or comparison between two or more things: a Markdown table (header row, separator row, rows).
- Information with many points: a bullet list, every point on its own line starting with "- ", short but
  complete.
- Anything else: short paragraphs.
Use "" as the transcript of side-talk segments.
TERMS: every medical or technical term you hear must be written, in the transcript, titles and questions,
exactly as (English term: Arabic meaning), for example (Cholecystitis: التهاب المرارة). English letters
may appear ONLY inside such parentheses.
Choose each Arabic equivalent by the medical meaning of the term in the context of the lecture, as used in
standard Arabic medical dictionaries (Unified Medical Dictionary). Never translate a medical term literally or by
its everyday meaning. Spell every English or Latin term correctly, and if a word sounds like a term but does not
fit the context, use the term that fits. If you are unsure, choose the most standard term and lower "confidence".
DIRECTION: all text is Arabic, right-to-left. Never start a sentence, a line or a title with English
letters and never write English sentences.
CONSTRAINTS:
- Use only what is said in the audio. Never invent facts.
- Times are integer seconds from the start of the audio, start < end. Segments of roughly 2 to 4
  minutes, at most 8 segments. Never merge distinct topics into one short segment.
- If unsure, set "relevant" to true and lower "confidence". If the audio is noisy, do your best, lower
  "confidence" and never refuse.
- Questions (at most 10): "time" is when the question starts, "end" is when its answer finishes,
  "text" is the question, "answer" is the answer given in the lecture, in Modern Standard Arabic
  (if no answer was given, write "لم تُذكر إجابة في التسجيل").
FORMAT: return ONLY valid JSON, no extra text (use \\n for line breaks inside strings):
{example}
"""
EXAMPLE = (
    '{"segments": [{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "title": "...", '
    '"transcript": "..."}],\n "questions": [{"time": 120, "end": 170, "text": "...", "answer": "..."}]}'
)


class TokenBucket:
    """يوزّع الطلبات على الدقيقة فلا تتجاوز حد Gemini المجاني (سبب أخطاء 429 عند تعدد الملفات)."""

    def __init__(self, per_minute, burst=4):
        self.rate = max(per_minute, 1) / 60.0
        self.burst = float(burst)
        self.tokens = float(burst)
        self.last = time.time()
        self.lock = threading.Lock()

    def take(self):
        while True:
            with self.lock:
                now = time.time()
                self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait = (1 - self.tokens) / self.rate
            time.sleep(min(wait, 5) + 0.05)


@st.cache_resource(show_spinner=False)
def get_runtime():
    """حالة مشتركة بين كل المستخدمين: بوابة الطلبات، ونماذج مشغولة مؤقتاً، ونماذج غير موجودة."""
    return {
        "gate": threading.BoundedSemaphore(MAX_REQUESTS_AT_ONCE),
        "ffmpeg": threading.BoundedSemaphore(2),
        "slots": threading.BoundedSemaphore(MAX_ACTIVE_JOBS),
        "cool": {},
        "kcool": {},
        "dead": set(),
        "rr": [0],
        "bucket": {},
    }


RUNTIME = get_runtime()


def retry_delay_of(message):
    match = re.search(r"retry(?:delay)?['\"]?\D{0,12}(\d+(?:\.\d+)?)\s*s", message, re.I)
    return float(match.group(1)) if match else None


def is_quota_error(message):
    low = message.lower()
    return "429" in low or "resource_exhausted" in low or "quota" in low


class _Models:
    def __init__(self, owner):
        self.owner = owner

    def generate_content(self, model, contents, config=None):
        return self.owner.generate(model, contents, config)


class MultiClient:
    """عدة مفاتيح Gemini: إن استُنفدت حصة مفتاح ينتقل الطلب إلى التالي. وعدد الطلبات في الدقيقة منظَّم."""

    def __init__(self, clients):
        self.clients = clients
        self.models = _Models(self)
        self.files = clients[0].files
        key = len(clients)
        if key not in RUNTIME["bucket"]:
            RUNTIME["bucket"][key] = TokenBucket(MAX_RPM * key, burst=min(4 * key, 12))
        self.bucket = RUNTIME["bucket"][key]

    def generate(self, model, contents, config):
        count = len(self.clients)
        start = RUNTIME["rr"][0] % count
        RUNTIME["rr"][0] += 1
        last = None
        now = time.time()
        for step in range(count):
            idx = (start + step) % count
            if RUNTIME["kcool"].get((idx, model), 0) > now:
                continue
            self.bucket.take()
            try:
                return self.clients[idx].models.generate_content(model=model, contents=contents, config=config)
            except Exception as error:
                message = str(error)
                if not is_quota_error(message):
                    raise
                daily = any(w in message.lower() for w in ("perday", "per day", "daily"))
                wait = 3600 if daily else min(retry_delay_of(message) or 30, 90)
                RUNTIME["kcool"][(idx, model)] = time.time() + wait
                last = error
        expiry = [t for (i, m), t in RUNTIME["kcool"].items() if m == model]
        RUNTIME["cool"][model] = min(expiry) if expiry else time.time() + 30
        if last is not None:
            raise last
        raise RuntimeError(f"429 RESOURCE_EXHAUSTED: quota exhausted for {model} on all keys")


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



GLOSSARY = {}  # لا قاموس مفروض: كل مصطلح يُراجع بحسب سياق المحاضرة
FIX_RE = re.compile(r"\(\s*([A-Za-z][A-Za-z \-']{2,60}?)\s*:\s*([^()\n]*?)\s*\)")


def fix_terms(text):
    return text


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
            summary = str(seg.get("summary", "") or "").strip()
            transcript = str(seg.get("transcript", "") or "").strip()
            title = str(seg.get("title", "") or "").strip()
        except (KeyError, TypeError, ValueError, AttributeError):
            continue

        if start < 0 or start >= max_seconds or end <= start:
            continue
        end = min(end, int(max_seconds))  # قصّ النهاية بدل حذف المقطع
        if relevant and not (transcript or summary):
            continue
        clean.append({
            "start": start,
            "end": end,
            "relevant": relevant,
            "confidence": min(max(confidence, 0.0), 1.0),
            "title": title or ("موضوع المحاضرة" if relevant else "حديث جانبي"),
            "summary": summary,
            "transcript": transcript or summary,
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
                answer = str(q.get("answer", "") or "").strip()
                end = int(q.get("end", stamp + 60))
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if end <= stamp:
                end = stamp + 60
            end = min(end, int(max_seconds))
            if 0 <= stamp <= max_seconds and question:
                questions.append({"time": stamp, "end": end, "text": question, "answer": answer})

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
    return min(300.0, max(20.0, base))  # لجزء واحد


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def compress_audio(audio_bytes, suffix, log):
    """يضغط الصوت إلى أحادي 16kHz بجودة كافية للكلام: يصغر الملف 5-10 أضعاف فيُرسل أسرع.
    يعيد (البايتات، الامتداد، هل ضُغط). لا يؤثر على التوقيتات."""
    if len(audio_bytes) < 2 * 1024 * 1024:
        return audio_bytes, suffix, False
    exe = ffmpeg_exe()
    if not exe:
        log("ffmpeg غير متوفر: أُرسل الملف الأصلي")
        return audio_bytes, suffix, False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in" + suffix)
            dst = os.path.join(tmp, "out.mp3")
            with open(src, "wb") as f:
                f.write(audio_bytes)
            with RUNTIME["ffmpeg"]:
                subprocess.run(
                    [exe, "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", dst],
                    check=True, timeout=900, capture_output=True,
                )
            with open(dst, "rb") as f:
                out = f.read()
        if 0 < len(out) < len(audio_bytes):
            log(f"ضُغط الملف من {len(audio_bytes) / 1048576:.1f} إلى {len(out) / 1048576:.1f} MB")
            return out, ".mp3", True
    except Exception as error:
        log(f"تعذّر الضغط: {str(error)[:120]}")
    return audio_bytes, suffix, False


def split_audio(audio_bytes, duration, log, seg_s=CHUNK_S, force=False):
    """يقطع MP3 المضغوط إلى أجزاء متساوية (بلا إعادة ترميز فهو سريع). يعيد [(بايتات، إزاحة بالثواني، طول)]."""
    single = [(audio_bytes, 0, duration)]
    exe = ffmpeg_exe()
    if not exe or not duration or (not force and duration <= seg_s * 1.5):
        return single
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp3")
            with open(src, "wb") as f:
                f.write(audio_bytes)
            with RUNTIME["ffmpeg"]:
                subprocess.run(
                    [exe, "-y", "-v", "error", "-i", src, "-f", "segment", "-segment_time", str(seg_s),
                     "-c", "copy", "-reset_timestamps", "1", os.path.join(tmp, "part_%03d.mp3")],
                    check=True, timeout=300, capture_output=True,
                )
            names = sorted(n for n in os.listdir(tmp) if n.startswith("part_"))
            parts = []
            for i, name in enumerate(names):
                with open(os.path.join(tmp, name), "rb") as f:
                    data = f.read()
                offset = i * seg_s
                parts.append((data, offset, max(1, min(seg_s, int(duration) - offset))))
        parts = [p for p in parts if p[2] >= 5] or parts  # نتجاهل ذيلاً أقصر من 5 ثوانٍ
        if len(parts) >= 2 and all(p[0] for p in parts):
            log(f"قُسّم الصوت إلى {len(parts)} أجزاء للتحليل المتوازي")
            return parts
    except Exception as error:
        log(f"تعذّر التقسيم: {str(error)[:120]}")
    return single


def pick_model(attempts, shift):
    """يختار النموذج: يتجنب المشغول مؤقتاً (بعد 429/503) وغير الموجود، ويبدّل بين المتاح."""
    now = time.time()
    alive = [m for m in MODELS if m not in RUNTIME["dead"]] or list(MODELS)
    healthy = [m for m in alive if RUNTIME["cool"].get(m, 0) <= now]
    pool = healthy or alive
    return pool[(attempts + shift) % len(pool)]


def analyze_chunk(client, data, prompt, max_seconds, log, tag, deadline, suffix=".mp3", shift=0):
    """تحليل جزء واحد: محاولات متعددة مع تبديل النموذج وانتظار متزايد عند الضغط."""
    from google.genai import types

    audio_part, uploaded = build_audio_part(client, data, suffix)
    think = hasattr(types, "ThinkingConfig")
    last_error = ""
    attempts = 0
    try:
        while attempts < MAX_ATTEMPTS and time.time() < deadline:
            model = pick_model(attempts, shift)
            try:
                with RUNTIME["gate"]:
                    response = client.models.generate_content(
                        model=model, contents=[prompt, audio_part], config=make_config(think)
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
                last_error = str(error)
                log(f"{tag} {model}: {last_error[:140]}")
                if think and "thinking" in last_error.lower():
                    think = False  # النموذج لا يدعم الإعداد: أعد المحاولة بدونه
                    continue
                attempts += 1
                lowered = last_error.lower()
                gone = ("404" in lowered or "not found" in lowered or "not supported" in lowered
                        or "no longer available" in lowered)
                if gone:
                    RUNTIME["dead"].add(model)  # النموذج غير متاح لهذا المفتاح: لا نعيد المحاولة معه أبداً
                elif is_quota_error(last_error):
                    RUNTIME["cool"].setdefault(model, time.time() + 30)
                elif is_temporary_api_error(error):
                    RUNTIME["cool"][model] = time.time() + 40
                    time.sleep(min(3 * 2 ** (attempts - 1), 20) * (0.7 + 0.6 * random.random()))
                    continue
                # هل بقي نموذج صالح الآن؟ إن لا، ننتظر انتهاء أقصر فترة راحة (أو نفشل فوراً إذا كانت الحصة اليومية منتهية)
                now = time.time()
                alive = [m for m in MODELS if m not in RUNTIME["dead"]]
                if not alive:
                    raise RuntimeError("لا يوجد نموذج متاح لهذا المفتاح. " + last_error[:200])
                if all(RUNTIME["cool"].get(m, 0) > now for m in alive):
                    soonest = min(RUNTIME["cool"][m] for m in alive) - now
                    if soonest > 600:
                        raise RuntimeError("QUOTA: " + last_error[:300])
                    time.sleep(min(max(soonest, 2), 30) + random.random())
        raise RuntimeError(last_error or "انتهت مهلة التحليل")
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass



def verify_terms(client, texts, log):
    """مراجعة كل مصطلح (English: عربي) بسياقه: تصحيح الإملاء إن كان مسموعاً خطأً وتصحيح المقابل العربي."""
    pairs = {}
    for text in texts:
        for match in FIX_RE.finditer(text or ""):
            term, arabic = match.group(1).strip(), match.group(2).strip()
            if term.lower() not in pairs:
                start = max(0, match.start() - 110)
                context = re.sub(r"\s+", " ", text[start:match.end() + 110])
                pairs[term.lower()] = {"term": term, "arabic": arabic, "context": context}
    items = list(pairs.values())[:60]
    if not items:
        return {}
    prompt = (
        "You are a senior medical translator and terminology reviewer. Each item is a term from a transcribed "
        "university lecture, with its sentence context. The term was transcribed from speech, so it may be "
        "misheard or misspelled. For each item: (1) decide the correct English/Latin term that fits the context, "
        "fixing misheard or misspelled words; (2) give the correct standard Arabic medical equivalent used in Arabic "
        "medical dictionaries (Unified Medical Dictionary) for that exact meaning in this context. Never translate "
        "literally or by the everyday meaning of the words. Think carefully about long multi-word terms and Latin "
        "terms. Arabic only for the equivalent, no English, no explanations, at most 8 words. Return ONLY a JSON "
        'object with the same items in the same order: {"items": [{"term": "...", "arabic": "..."}]}\nInput:\n'
        + json.dumps(items, ensure_ascii=False)
    )

    def call():
        model = pick_model(0, 0)
        with RUNTIME["gate"]:
            response = client.models.generate_content(model=model, contents=[prompt], config=make_config(False))
        return parse_json(response.text)

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        data = pool.submit(call).result(timeout=70)
    except Exception as error:
        log(f"مراجعة المصطلحات تخطّيناها: {str(error)[:80]}")
        return {}
    finally:
        pool.shutdown(wait=False)
    fixed = {}
    entries = data.get("items") if isinstance(data, dict) else None
    keys = list(pairs)
    for index, entry in enumerate(entries if isinstance(entries, list) else []):
        try:
            term = str(entry["term"]).strip()
            arabic = str(entry["arabic"]).strip()
        except (KeyError, TypeError):
            continue
        key = term.lower() if term.lower() in pairs else (keys[index] if index < len(keys) else None)
        if key and 0 < len(arabic) <= 70 and "(" not in arabic and ")" not in arabic \
                and re.search(r"[\u0600-\u06ff]", arabic) and re.fullmatch(r"[A-Za-z][A-Za-z \-']{1,60}", term):
            fixed[key] = (term, arabic)
    return fixed


def apply_terms(text, fixed):
    if not fixed or not text:
        return text

    def one(match):
        key = match.group(1).strip().lower()
        if key in fixed:
            term, arabic = fixed[key]
            return f"({term}: {arabic})"
        return match.group(0)

    return FIX_RE.sub(one, text)


def process(client, audio_bytes, suffix, subject, duration=None, stage_callback=None,
            log_callback=None, progress_callback=None, **_ignored):
    """يحلل التسجيل: أجزاء بالتوازي، ثم يعيد الأجزاء الفاشلة مقسّمة إلى أصغر. يعيد dict بالحالة والنتائج."""

    def stage(name):
        if stage_callback:
            stage_callback(name)

    def log(message):
        if log_callback:
            log_callback(message)

    def progress(done, total):
        if progress_callback:
            progress_callback(done, total)

    try:
        stage("preparing")
        audio_bytes, suffix, compressed = compress_audio(audio_bytes, suffix, log)
        chunks = split_audio(audio_bytes, duration, log) if compressed else [(audio_bytes, 0, duration)]
        sfx = ".mp3" if compressed else suffix
        total = len(chunks)

        stage("analyzing")
        progress(0, total)

        def analyze(data, length, tag, index, count, deadline, shift):
            note = ""
            if count > 1:
                note = (
                    f"\\nNOTE: this audio is part {index + 1} of {count} of a longer lecture. Analyse only this "
                    "part. Time stamps start at 0 at the beginning of this part. A topic may begin before or "
                    "continue after this part; that is fine.\\n"
                )
            prompt = PROMPT.format(
                subject=subject.strip() or "unspecified",
                length=f"{int(length)} seconds" if length else "unknown",
                example=EXAMPLE,
            ) + note
            max_seconds = (length if length else MAX_MINUTES * 60) + 5
            return analyze_chunk(client, data, prompt, max_seconds, log, tag, deadline, sfx, shift)

        def run_pass(tasks, deadline, shift, on_done=None):
            ok, err = {}, {}
            with ThreadPoolExecutor(max_workers=min(len(tasks), MAX_PARALLEL)) as pool:
                futures = {
                    pool.submit(analyze, data, length, tag, idx, cnt, deadline, shift): key
                    for key, (data, length, tag, idx, cnt) in tasks.items()
                }
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        ok[key] = future.result()
                    except Exception as error:
                        err[key] = str(error)
                    if on_done:
                        on_done()
            return ok, err

        counter = {"done": 0}

        def tick():
            counter["done"] += 1
            progress(counter["done"], total)

        first = {
            i: (c[0], c[2], f"[{i + 1}/{total}]" if total > 1 else "", i, total) for i, c in enumerate(chunks)
        }
        waves = math.ceil(total / MAX_PARALLEL)
        ok1, err1 = run_pass(first, time.time() + max(JOB_DEADLINE_S, 150 * waves + 120), 0, tick)

        pieces = [(chunks[i][1], res) for i, res in ok1.items()]  # (إزاحة بالثواني، (مقاطع، أسئلة))
        last_error = next(iter(err1.values()), "")
        regions = [(chunks[i][0], chunks[i][1], chunks[i][2]) for i in err1]
        rounds = 0
        while regions and rounds < 2:
            # الأجزاء الفاشلة فقط: تُقسّم إلى نصفين (رد أصغر وأسرع) وتُرسل بنموذج مختلف
            rounds += 1
            log(f"إعادة تحليل {len(regions)} جزء (الجولة {rounds})")
            tasks, meta = {}, {}
            k = 0
            for data, offset, length in regions:
                parts = [(data, 0, length)]
                if compressed and length and length > 90:
                    parts = split_audio(data, length, log, seg_s=int(length / 2) + 1, force=True)
                for j, (pdata, poff, plen) in enumerate(parts):
                    tasks[k] = (pdata, plen, f"[R{rounds}.{k + 1}]", j, len(parts))
                    meta[k] = (pdata, offset + poff, plen)
                    k += 1
            ok2, err2 = run_pass(tasks, time.time() + max(RETRY_DEADLINE_S, 60 * len(tasks) + 60), rounds)
            for key, res in ok2.items():
                pieces.append((meta[key][1], res))
            regions = [meta[key] for key in err2]
            for key in err2:
                last_error = err2[key]
        missing = [(o, o + int(ln or CHUNK_S)) for _, o, ln in regions]
        progress(total, total)

        if not pieces:
            return {
                "status": "error",
                "message": "تعذّرت معالجة التسجيل حالياً. يرجى المحاولة بعد قليل.",
                "quota": is_quota_error(last_error) or last_error.startswith("QUOTA"),
                "detail": last_error,
            }

        segments, questions = [], []
        for offset, (segs, qs) in pieces:
            for seg in segs:
                segments.append({**seg, "start": seg["start"] + offset, "end": seg["end"] + offset})
            for q in qs:
                questions.append({**q, "time": q["time"] + offset, "end": q["end"] + offset})
        try:
            texts = [x.get(k, "") for x in segments for k in ("title", "transcript")]
            texts += [x.get(k, "") for x in questions for k in ("text", "answer")]
            fixed = verify_terms(client, texts, log)
            if fixed:
                for x in segments:
                    x["title"], x["transcript"] = apply_terms(x.get("title"), fixed), apply_terms(x.get("transcript"), fixed)
                for x in questions:
                    x["text"], x["answer"] = apply_terms(x.get("text"), fixed), apply_terms(x.get("answer"), fixed)
        except Exception as error:
            log(f"مراجعة المصطلحات: {str(error)[:80]}")
        stage("complete")
        return {
            "status": "ok",
            "segments": sorted(segments, key=lambda x: x["start"]),
            "questions": sorted(questions, key=lambda x: x["time"]),
            "missing": sorted(missing),
        }
    except Exception as error:
        return {
            "status": "error",
            "message": "تعذّر تجهيز الملف أو الاتصال بخدمة التحليل.",
            "detail": str(error),
        }


# ---------------- المهام الخلفية (تبقى بعد تحديث الصفحة) ----------------

ENH_FILTER = (
    "highpass=f=90,lowpass=f=7600,"                                   # قص ما خارج نطاق الكلام
    "afftdn=nr=14:nf=-32:tn=1,"                                       # تقليل الضوضاء المستمرة
    "agate=threshold=0.012:ratio=1.8:attack=15:release=300,"          # كتم الضوضاء بين الكلمات
    "equalizer=f=2800:t=q:w=1.2:g=3,"                                 # إبراز وضوح الكلام
    "dynaudnorm=f=200:g=21:p=0.9:m=20:s=12,"                          # رفع الأصوات الخافتة (المحاضر البعيد والمناقِش)
    "acompressor=threshold=0.1:ratio=3:attack=20:release=250:makeup=2,"
    "alimiter=limit=0.95"
)


def enh_path(job, kind):
    return JOB_DIR / f"{job['id']}.{kind}.mp3"


def run_enhance(src_path, out_path, keep=None):
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg غير متوفر")
    chain = ENH_FILTER
    if keep:
        expr = "+".join(f"between(t\\,{a}\\,{b})" for a, b in keep)
        chain = f"aselect={expr},asetpts=N/SR/TB," + chain
    with RUNTIME["ffmpeg"]:
        subprocess.run(
            [exe, "-y", "-v", "error", "-i", str(src_path), "-vn", "-af", chain,
             "-ac", "1", "-ar", "24000", "-b:a", "48k", str(out_path)],
            check=True, timeout=600, capture_output=True,
        )


def relevant_ranges(result):
    ranges = sorted(
        (int(sg["start"]), int(sg["end"])) for sg in result.get("segments", []) if sg.get("relevant", True)
    )
    merged = []
    for a, b in ranges:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def make_enhanced(job):
    """في خيط خلفي بعد انتهاء التحليل: نسخة محسّنة كاملة (للمقاطع) ونسخة منقّاة بلا حديث جانبي."""
    try:
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        src = JOB_DIR / f"{job['id']}.src{job.get('suffix') or '.mp3'}"
        src.write_bytes(job_audio(job))
        try:
            run_enhance(src, enh_path(job, "enh"))
            keep = relevant_ranges(job["result"])
            if keep:
                run_enhance(src, enh_path(job, "clean"), keep)
            job["enh"] = "ready"
        finally:
            src.unlink(missing_ok=True)
    except Exception as error:
        job["enh"] = "failed"
        job["log"].append(f"enhance: {str(error)[:120]}")
    save_job(job)


BUSY_KEYS = ("503", "429", "UNAVAILABLE", "EXHAUSTED", "OVERLOAD", "HIGH DEMAND")


def note_log(job, message):
    job["log"].append(message)
    if any(key in message.upper() for key in BUSY_KEYS):
        job["busy_at"] = time.time()


def _cache_path(job):
    return JOB_DIR / f"cache_{job.get('fkey')}.json" if job.get("fkey") else None


def load_cached_result(job):
    path = _cache_path(job)
    try:
        if path and path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") == "ok" and result.get("segments"):
                job["log"].append("نتيجة محفوظة لهذا الملف")
                return result
    except Exception:
        pass
    return None


def save_cached_result(job, result):
    path = _cache_path(job)
    try:
        # لا نحفظ نتيجة ناقصة (فيها أجزاء لم تكتمل)
        if path and result.get("status") == "ok" and result.get("segments") and not result.get("missing"):
            JOB_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def run_job(job, client):
    """تعمل في خيط خلفي: لا تستخدم st هنا أبداً. تنتظر دورها إن كانت هناك تحليلات أخرى جارية."""
    job["stage"] = "queued"
    RUNTIME["slots"].acquire()
    try:
        job["started"] = time.time()
        job["stage"] = "preparing"
        result = load_cached_result(job)  # الملف نفسه حُلّل من قبل: نعيد نتيجته بلا استهلاك حصة
        if result is None:
            result = process(
                client, job_audio(job), job["suffix"], job["subject"], job["duration"],
                stage_callback=lambda s: job.update(stage=s),
                progress_callback=lambda d, t: job.update(chunks_done=d, chunks_total=t),
                log_callback=lambda m: note_log(job, m),
            )
            save_cached_result(job, result)
    except Exception as error:
        result = {"status": "error", "message": "حدث خطأ غير متوقع.", "detail": str(error)}
    finally:
        RUNTIME["slots"].release()
    result["subject"] = job["subject"]
    job["result"] = result
    job["status"] = "done" if result["status"] == "ok" else "error"
    job["finished"] = time.time()
    save_job(job)
    if result["status"] == "ok":
        job["enh"] = "pending"
        threading.Thread(target=make_enhanced, args=(job,), daemon=True).start()
    else:
        job["enh"] = "none"
    if (JOB_DIR / f"{job['id']}.audio").exists():
        job["audio"] = None  # الصوت محفوظ على القرص: نحرر الذاكرة

JOB_DIR = Path(tempfile.gettempdir()) / "naqi_jobs"
JOB_ID_RE = re.compile(r"[0-9a-f]{12}")


def save_job(job, with_audio=False):
    """يحفظ حالة المهمة على القرص: إن أُعيد تشغيل بايثون (لا الحاوية) تُستعاد النتيجة."""
    try:
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        if with_audio:
            (JOB_DIR / f"{job['id']}.audio").write_bytes(job["audio"])
        meta = {k: v for k, v in job.items() if k != "audio"}
        tmp = JOB_DIR / f"{job['id']}.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        tmp.replace(JOB_DIR / f"{job['id']}.json")
    except Exception:
        pass  # الحفظ تحسين اختياري ولا يجوز أن يوقف التطبيق


def get_job(jobs, job_id):
    """من الذاكرة أولاً، ثم من القرص (بعد إعادة تشغيل الخادم)."""
    if not job_id or not JOB_ID_RE.fullmatch(str(job_id)):
        return None
    job = jobs.get(job_id)
    if job is not None:
        return job
    try:
        meta = json.loads((JOB_DIR / f"{job_id}.json").read_text(encoding="utf-8"))
        meta["audio"] = None  # يُقرأ من القرص عند التشغيل فقط
    except Exception:
        return None
    if time.time() - meta.get("created", 0) > JOB_TTL_S:
        return None
    if meta.get("status") == "running":  # المعالجة كانت جارية فتوقفت مع إعادة التشغيل
        meta["status"] = "error"
        meta["result"] = {
            "status": "error",
            "message": "توقّفت المعالجة لأن الخادم أُعيد تشغيله أثناء التحليل. ارفع التسجيل من جديد.",
            "detail": "server restarted while the job was running",
            "subject": meta.get("subject", ""),
        }
    if meta.get("enh") == "pending" or meta.get("enh") == "ready":
        meta["enh"] = "ready" if enh_path(meta, "enh").exists() else "failed"
    jobs[job_id] = meta
    return meta


def purge_jobs(jobs):
    try:
        for path in JOB_DIR.glob("*"):
            if time.time() - path.stat().st_mtime > (86400 if path.name.startswith("cache_") else JOB_TTL_S):
                path.unlink(missing_ok=True)
    except Exception:
        pass
    now = time.time()
    for jid in [j for j, v in jobs.items() if v["status"] != "running" and now - v["created"] > JOB_TTL_S]:
        jobs.pop(jid, None)
    while len(jobs) >= MAX_JOBS:
        finished = [j for j, v in jobs.items() if v["status"] != "running"]
        if not finished:
            break  # لا نحذف مهمة جارية أبداً
        jobs.pop(min(finished, key=lambda j: jobs[j]["created"]), None)


def start_job(jobs, client, audio_bytes, name, suffix, subject, duration, with_tx=True, fkey=""):
    purge_jobs(jobs)
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "name": name, "suffix": suffix, "subject": subject.strip(),
        "duration": duration, "audio": None, "with_tx": with_tx, "fkey": fkey,
        "mime": MIME.get(suffix, "audio/mpeg"),
        "status": "running", "stage": "queued", "log": [],
        "created": time.time(), "result": None,
    }
    jobs[job_id] = job
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    (JOB_DIR / f"{job_id}.audio").write_bytes(audio_bytes)  # على القرص لا في الذاكرة: يتحمل ملفات كثيرة وكبيرة
    save_job(job)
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
.stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th { direction: rtl; text-align: right; unicode-bidi: isolate; }
.stMarkdown table { border-collapse: collapse; width: 100%; margin: .4rem 0; }
.stMarkdown th, .stMarkdown td { border: 1px solid rgba(120,170,255,.4); padding: .4rem .7rem; }
.stMarkdown th { background: rgba(79,216,255,.14); color: #fff; }
bdi { unicode-bidi: isolate; display: inline-block; max-width: 100%; }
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
.up-head, .stMarkdown .up-head { text-align: center !important; display: flex; flex-direction: column; align-items: center; width: 100%; }
.stMarkdown .up-head h2, .stMarkdown .up-head p { text-align: center !important; width: 100%; margin-left: auto; margin-right: auto; }
.up-head .pills { display: flex; flex-direction: row; flex-wrap: nowrap; justify-content: center; align-items: center; gap: .4rem; width: 100%; }
.up-head .pills .pill { margin: .2rem 0 .8rem; padding: .4rem .9rem; white-space: nowrap; flex: 0 0 auto; }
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
div[data-testid="InputInstructions"] { display: none !important; }
div[data-testid="stTextInputRootElement"]::after { content: "Press Enter to apply"; position: absolute; left: 12px; top: 50%;
  transform: translateY(-50%); font-size: .72rem; color: #8fa4d4; pointer-events: none; direction: ltr; white-space: nowrap;
  opacity: 0; transition: opacity .15s; line-height: 1; }
div[data-testid="stTextInputRootElement"]:focus-within::after { opacity: 1; }
/* انقطاع الإنترنت: تبقى الصفحة ظاهرة وقابلة للتصفح والقراءة بدل أن تبهت أو تُخفى */
[data-stale="true"], .stale-element, [data-testid="stale-element"] { opacity: 1 !important; filter: none !important; transition: none !important; }
[data-testid="stConnectionStatus"] { position: fixed !important; top: auto !important; bottom: 10px !important; left: 10px !important;
  right: auto !important; z-index: 50; background: rgba(15,27,74,.92); border: 1px solid rgba(79,216,255,.4); border-radius: 12px;
  padding: .3rem .8rem; font-size: .8rem; }
.stApp, [data-testid="stAppViewContainer"], section.main { pointer-events: auto !important; overflow-y: auto; }
.enh-list { margin: .2rem 0 .6rem; color: #cfe0ff; line-height: 2; }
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
.tx-box { white-space: pre-wrap; direction: rtl; text-align: right; unicode-bidi: isolate; background: rgba(255,255,255,.06); border-radius: 12px;
  border-right: 3px solid #4fd8ff; padding: .8rem 1rem; color: #e6efff; line-height: 1.9; font-size: .95rem; }
div[data-testid="stCheckbox"] p { color: #dbe7ff; }
.q-row { background: rgba(255,255,255,.06); border-radius: 16px; padding: .65rem 1rem; margin: .4rem 0;
  border: 1px solid rgba(120,170,255,.28); color: #e6efff; direction: rtl; unicode-bidi: isolate; }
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
    f'<div class="pills"><span class="pill">M4A {NOTE_ICON}</span><span class="pill">WAV {BARS_ICON}</span>'
    f'<span class="pill">MP3 {NOTE_ICON}</span></div></div>'
)
UPLOAD_FOOT = (
    f'<div class="limit-note">الحد الأقصى {MAX_MB} ميجا للملف، وحتى {MAX_FILES} ملفات معاً</div>'
)
FOOTER = ""


def job_percent(job):
    """نسبة تقديرية: تتقدم مع الزمن وتقفز عند اكتمال كل جزء. لا تتجمد عند 90."""
    if job["status"] != "running":
        return 100
    if job["stage"] == "queued":
        return 0
    elapsed = time.time() - (job.get("started") or job["created"])
    if job["stage"] == "preparing":
        return min(10, int(elapsed * 3))
    total = job.get("chunks_total") or 1
    done = job.get("chunks_done") or 0
    chunk_len = min(job.get("duration") or CHUNK_S, CHUNK_S)
    expected = estimate_seconds(chunk_len, True) * math.ceil(total / MAX_PARALLEL)
    by_time = 10 + 80 * (1 - math.exp(-elapsed / expected))
    by_done = 10 + 85 * done / total
    crawl = 9 * (1 - math.exp(-max(0.0, elapsed - 2 * expected) / (3 * expected)))
    return min(99, int(max(by_done, by_time) + crawl))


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


def uniq_svg(svg, uid):
    """معرّفات التدرجات داخل SVG يجب أن تكون فريدة لكل ملف، وإلا اختفت الأيقونات في التبويبات الأخرى."""
    ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', svg))
    for name in ids:
        svg = svg.replace(f'id="{name}"', f'id="{name}-{uid}"').replace(f"url(#{name})", f"url(#{name}-{uid})")
    return svg


def steps_html(active, percent=0, queued=False, uid="x"):
    done0 = active > 0
    c0 = uniq_svg(CHECK_ICON if done0 else ARROW_ICON, uid)
    wave = uniq_svg(WAVE_ICON, uid)
    doc = uniq_svg(DOC_ICON, uid)
    cls0 = "" if done0 else "on"
    cls1 = "wave" + ("" if active >= 1 else " dim")
    if queued:
        note = "هناك ملفات أخرى قيد التحليل الآن، وسيبدأ تحليل ملفك تلقائياً."
    else:
        note = "نوشك على الانتهاء..." if percent >= 90 else ""
    return (
        '<div class="prog"><div class="prog-row">'
        f'<div class="p-main"><div class="p-title"><span>جاري تحليل المحاضرة...</span><b>{percent}%</b></div>'
        f'<div class="pbar"><div class="pfill" style="width:{max(percent, 4)}%"></div></div>'
        f'<div class="p-sub"><span>{100 - percent}% متبقٍ</span></div></div></div>'
        '<div class="tl">'
        f'<div class="tstep {cls0}"><div class="tcirc">{c0}</div>تم تجهيز الملف</div><div class="cn"></div>'
        f'<div class="tstep {cls1}"><div class="wv-box">{wave}</div>جاري التحليل والتلخيص</div><div class="cn"></div>'
        f'<div class="tstep dim"><div class="tcirc">{doc}</div>عرض النتائج</div></div>'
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


TERM_RE = re.compile(r"\(([A-Za-z][^()\n]*)\)")


def rich(text):
    """يهرّب HTML ثم يعزل كل مصطلح (English: عربي) داخل bdi فلا يختلط اتجاه الكلام."""
    safe = html.escape(text or "", quote=False)
    return TERM_RE.sub(lambda m: f'<bdi dir="rtl">({m.group(1)})</bdi>', safe)


def job_audio(job):
    """الصوت الأصلي: من الذاكرة إن وُجد وإلا من القرص."""
    if job.get("audio"):
        return job["audio"]
    try:
        return (JOB_DIR / f"{job['id']}.audio").read_bytes()
    except OSError:
        return b""


def clip_bytes(job, start, end):
    """مقطع صغير مقصوص من التسجيل (بدل إرسال الملف كله): أسرع وأخف ولا يعلّق الصفحة."""
    start, end = max(0, int(start)), int(end or 0)
    if end <= start:
        return None
    enhanced = job.get("enh") == "ready" and enh_path(job, "enh").exists()
    out = JOB_DIR / f"{job['id']}.clip_{start}_{end}_{'e' if enhanced else 'o'}.mp3"
    try:
        if out.exists():
            return out.read_bytes()
        src = enh_path(job, "enh") if enhanced else JOB_DIR / f"{job['id']}.audio"
        exe = ffmpeg_exe()
        if not exe or not src.exists():
            return None
        with RUNTIME["ffmpeg"]:
            subprocess.run(
                [exe, "-y", "-v", "error", "-ss", str(start), "-t", str(end - start + 1), "-i", str(src),
                 "-vn", "-ac", "1", "-ar", "24000", "-b:a", "48k", str(out)],
                check=True, timeout=120, capture_output=True,
            )
        return out.read_bytes()
    except Exception:
        return None


def play_clip(job, start, end=None):
    """تشغيل مقطع محدد. المقطع المقصوص أولاً، وإن تعذر فالتسجيل كاملاً من نقطة البداية."""
    clip = clip_bytes(job, start, end) if end else None
    if clip:
        st.audio(clip, format="audio/mpeg", autoplay=True)
        return
    mime = job["mime"]
    audio = None
    if job.get("enh") == "ready":
        try:
            audio, mime = enh_path(job, "enh").read_bytes(), "audio/mpeg"
        except OSError:
            audio = None
    audio = audio or job_audio(job)
    if not audio:
        st.warning("الصوت الأصلي لم يعد متاحاً. ارفع التسجيل من جديد.")
        return
    kwargs = {"format": mime, "start_time": int(start)}
    if end:
        kwargs["end_time"] = int(end)
    try:
        st.audio(audio, autoplay=True, **kwargs)
    except TypeError:
        kwargs.pop("end_time", None)
        st.audio(audio, **kwargs)


def clip_toggle(label, key, clip_key, job, start, end):
    """زر واحد: يفتح المقطع ويغلق أي مقطع آخر مفتوح، وضغطه مرة ثانية يغلقه."""
    playing = st.session_state.get("active_clip") == clip_key
    if st.button("⏹ إغلاق التسجيل" if playing else label, key=key):
        st.session_state["active_clip"] = None if playing else clip_key
        st.rerun(scope="fragment")
    if playing:
        play_clip(job, start, end)


def play_segment(job, start):
    play_clip(job, start)


@st.fragment(run_every=2)
def job_status_panel(job_id):
    """يتحدث كل ثانيتين دون إعادة تحميل الصفحة، وعند الانتهاء يعرض النتائج."""
    job = JOBS.get(job_id) or get_job(JOBS, job_id)
    if job is None:
        st.warning("لم يعد هذا التحليل متاحاً. ارفع التسجيل من جديد.")
        return
    if job["status"] != "running":
        st.rerun()
        return
    active = {"queued": 0, "preparing": 0, "analyzing": 1, "complete": 2}.get(job["stage"], 0)
    st.markdown(steps_html(active, job_percent(job), job["stage"] == "queued", job_id), unsafe_allow_html=True)


def normalize_result(result):
    """يُكمل الحقول الناقصة (نتائج محفوظة بصيغة أقدم) فلا يتعطل العرض أبداً."""
    segments = []
    for seg in result.get("segments") or []:
        try:
            start, end = int(seg["start"]), int(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        relevant = bool(seg.get("relevant", True))
        text = str(seg.get("transcript") or seg.get("summary") or "").strip()
        title = str(seg.get("title") or "").strip()
        if not title:
            title = " ".join(text.replace("*", " ").split()[:6]) if text else ""
        try:
            confidence = float(seg.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        segments.append({
            "start": start, "end": max(end, start + 1), "relevant": relevant, "confidence": confidence,
            "title": fix_terms(title) or ("موضوع المحاضرة" if relevant else "حديث جانبي"), "transcript": fix_terms(text),
        })
    questions = []
    for q in result.get("questions") or []:
        try:
            stamp = int(q["time"])
        except (KeyError, TypeError, ValueError):
            continue
        questions.append({
            "time": stamp, "end": int(q.get("end") or stamp + 60),
            "text": fix_terms(str(q.get("text") or "")), "answer": fix_terms(str(q.get("answer") or "")),
        })
    return {**result, "segments": segments, "questions": questions, "missing": result.get("missing") or []}


def _render_results(job_id):
    """داخل fragment: الضغط على زر أو مفتاح لا يعيد تشغيل الصفحة كلها (أسرع)."""
    job = JOBS.get(job_id)
    result = job["result"] if job else None
    if not result:
        return
    if result.get("status") != "ok":
        st.error(result.get("message", "حدث خطأ غير متوقع."))
        with st.expander("التفاصيل التقنية"):
            st.code(result.get("detail", "لا توجد تفاصيل إضافية"))
            if job["log"]:
                st.code("\n".join(job["log"]))
        return

    result = normalize_result(result)
    segments = result["segments"]
    if not segments:
        st.info("لم تُرصد مقاطع في هذا التسجيل.")
        return
    total = sum(s["end"] - s["start"] for s in segments)
    useful = sum(s["end"] - s["start"] for s in segments if s["relevant"])
    n_relevant = sum(1 for s in segments if s["relevant"])
    side_pct = round(100 * (total - useful) / total) if total else 0

    st.markdown('<div class="section-title">💧 نتيجة التنقية</div>', unsafe_allow_html=True)
    kid = job_id
    payload = json.dumps(result, ensure_ascii=False)
    subject = job.get("subject") or ""
    col_a, col_b = st.columns(2)
    for column, kind, label, fname, mime in (
        (col_a, "docx", "⬇ تنزيل التفريغ Word", "naqi_transcript.docx",
         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        (col_b, "pdf", "⬇ تنزيل التفريغ PDF", "naqi_transcript.pdf", "application/pdf"),
    ):
        with column:
            try:
                st.download_button(label, build_export(kind, subject, payload), file_name=fname,
                                   mime=mime, key=f"dl_{kind}_{kid}")
            except Exception as error:
                st.button(label, disabled=True, key=f"dl_{kind}_{kid}_off")
                st.caption(f"تعذّر تجهيز الملف: {str(error)[:120]}")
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

    if result.get("missing"):
        ranges = "، ".join(f"{fmt(a)}–{fmt(b)}" for a, b in result["missing"])
        st.warning(f"لم يكتمل تحليل هذه الأجزاء بسبب ازدحام مؤقت عند الخدمة: {ranges}. باقي النتائج كاملة، ويمكنك إعادة رفع التسجيل لتحليل هذه الأجزاء.")
    with st.container(key="side_box"):
        show_all = st.toggle("اعرض المقاطع الجانبية أيضاً", value=False, key=f"show_side_{job_id}")
    for item in segments:
        if not (item["relevant"] or show_all):
            continue
        with st.expander(
            f"{'💧' if item['relevant'] else '◦'} {item['title']}  |  {fmt(item['start'])} – {fmt(item['end'])}",
            expanded=item["relevant"],
        ):
            clip_toggle("▶ استمع من هنا", f"play_{job_id}_{item['start']}", ("s", job_id, item["start"]), job, item["start"], item["end"])
            if item.get("transcript"):
                st.markdown('<div class="tx-title">📝 التفريغ النصي</div>', unsafe_allow_html=True)
                st.markdown(rich(item["transcript"]), unsafe_allow_html=True)
            st.caption(f"درجة الثقة: {item['confidence']:.0%}")

    st.markdown('<div class="section-title">❓ الأسئلة المطروحة في المحاضرة</div>', unsafe_allow_html=True)
    questions = result.get("questions", [])
    if not questions:
        st.write("لم تُرصد أسئلة في هذا التسجيل.")
    for i, q in enumerate(questions):
        st.markdown(
            f'<div class="q-row"><span class="q-time">{fmt(q["time"])}</span><b>{rich(q["text"])}</b></div>',
            unsafe_allow_html=True,
        )
        if q.get("answer"):
            st.markdown('<div class="tx-title">💡 الإجابة</div>', unsafe_allow_html=True)
            st.markdown(rich(q["answer"]), unsafe_allow_html=True)
        clip_toggle("▶ استمع للسؤال وإجابته", f"playq_{job_id}_{i}", ("q", job_id, i), job, q["time"], q["end"])



# ---------------- التصدير: Word و PDF (عربي من اليمين لليسار) ----------------
import unicodedata
from io import BytesIO

INLINE_RE = re.compile(r"\*\*(.+?)\*\*|(\([A-Za-z][^()\n]*\))")
NBSP = " "


def parse_blocks(text):
    """يحوّل Markdown البسيط إلى كتل: فقرة، نقطة، جدول."""
    lines = [ln.rstrip() for ln in (text or "").replace("\r", "").split("\n")]
    blocks, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append(("table", rows))
        elif re.match(r"^([-*•]|\d+[.)])\s+", line):
            blocks.append(("li", re.sub(r"^([-*•]|\d+[.)])\s+", "", line)))
            i += 1
        else:
            blocks.append(("p", line))
            i += 1
    return blocks


def inline_parts(text):
    """يقسم النص إلى (نص، غامق، مصطلح). المصطلح الإنجليزي كتلة واحدة لا تنقسم بين سطرين."""
    parts, pos = [], 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], False, False))
        if m.group(1) is not None:
            parts.append((m.group(1), True, False))
        else:
            parts.append((m.group(2).replace(" ", NBSP).replace("(", "(\u2060", 1).replace(")", "\u2060)"), False, True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False, False))
    return parts


def export_sections(job, result):
    """البيانات المشتركة للتصدير: عنوان ثم مقاطع مهمة ثم أسئلة."""
    result = normalize_result(result)
    sections = []
    for item in result["segments"]:
        if item["relevant"]:
            sections.append({
                "title": item["title"], "time": f'من {fmt(item["start"])} إلى {fmt(item["end"])}',
                "blocks": parse_blocks(item["transcript"]),
            })
    questions = [{"time": fmt(q["time"]), "text": q["text"], "answer": q["answer"]} for q in result["questions"]]
    return (job.get("subject") or "").strip(), sections, questions


# ----- Word -----
def build_docx(subject, sections, questions):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(14)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), "Traditional Arabic" if attr == "w:cs" else "Arial")
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), "32")
    rpr.append(szcs)

    def rtl_par(par):
        ppr = par._p.get_or_add_pPr()
        ppr.append(OxmlElement("w:bidi"))
        return par

    def add_runs(par, text, size=None, bold_all=False, color=None):
        for chunk, bold, is_term in inline_parts(text):
            run = par.add_run(chunk)
            run.font.rtl = not is_term
            run.font.bold = bold or bold_all
            if bold or bold_all:
                run._r.get_or_add_rPr().append(OxmlElement("w:bCs"))
            if size:
                run.font.size = Pt(size)
                szc = OxmlElement("w:szCs")
                szc.set(qn("w:val"), str(int(size * 2)))
                run._r.get_or_add_rPr().append(szc)
            if color:
                run.font.color.rgb = RGBColor.from_string(color)

    def par(text, size=None, bold=False, color=None, space_after=6, style=None):
        p = rtl_par(doc.add_paragraph(style=style))
        p.paragraph_format.space_after = Pt(space_after)
        add_runs(p, text, size, bold, color)
        return p

    def shade(cell, fill):
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcpr.append(shd)

    def table(rows):
        cols = max(len(r) for r in rows)
        tbl = doc.add_table(rows=len(rows), cols=cols)
        tbl.style = "Table Grid"
        tblpr = tbl._tbl.tblPr
        tblpr.append(OxmlElement("w:bidiVisual"))
        for r, row in enumerate(rows):
            for c in range(cols):
                cell = tbl.cell(r, c)
                cell.text = ""
                p = rtl_par(cell.paragraphs[0])
                add_runs(p, row[c] if c < len(row) else "", 11, bold_all=(r == 0))
                if r == 0:
                    shade(cell, "DCE9FF")
        doc.add_paragraph()

    par("NAQI — نَقِيّ", 22, True, "1F3A8A")
    par(subject or "تفريغ المحاضرة", 16, True, "1F3A8A", 12)
    for sec in sections:
        par(sec["title"], 15, True, "1F3A8A", 2)
        for kind, payload in sec["blocks"]:
            if kind == "table":
                table(payload)
            elif kind == "li":
                par("• " + payload, space_after=3)
            else:
                par(payload)
    if questions:
        par("الأسئلة المطروحة في المحاضرة", 15, True, "1F3A8A", 6)
        for q in questions:
            par(f'{q["text"]} ({q["time"]})', bold=True, space_after=2)
            par(q["answer"], space_after=8)
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


# ----- PDF: تشكيل الحروف وترتيب الاتجاه بدون مكتبات خارجية -----
_FORMS = {}
_LIGS = {}
for _cp in range(0xFE70, 0xFF00):
    _d = unicodedata.decomposition(chr(_cp))
    if not _d.startswith("<"):
        continue
    _tag, *_rest = _d.split()
    _tag = _tag.strip("<>")
    if len(_rest) == 1:
        _FORMS.setdefault(chr(int(_rest[0], 16)), {})[_tag] = chr(_cp)
    elif len(_rest) == 2 and _rest[0] == "0644":
        _LIGS.setdefault(chr(int(_rest[1], 16)), {})[_tag] = chr(_cp)
_MIRROR = str.maketrans("()[]{}<>", ")(][}{><")
_DIACRITICS = set(chr(c) for c in range(0x064B, 0x0653)) | {"ـ", "ٰ"}


def _is_ar(ch):
    return "؀" <= ch <= "ۿ" or "ﭐ" <= ch <= "﻿"


def shape_chars(chars):
    """chars: قائمة (حرف، غامق). تعيد أشكال العرض المتصلة بالترتيب المنطقي."""
    chars = [c for c in chars if c[0] not in _DIACRITICS]
    out, i, n = [], 0, len(chars)

    def joins_prev(idx):
        return idx > 0 and chars[idx - 1][0] in _FORMS and "initial" in _FORMS[chars[idx - 1][0]]

    while i < n:
        ch, bold = chars[i]
        if ch not in _FORMS:
            out.append((ch, bold))
            i += 1
            continue
        prev = joins_prev(i)
        if ch == "ل" and i + 1 < n and chars[i + 1][0] in _LIGS:
            forms = _LIGS[chars[i + 1][0]]
            out.append((forms.get("final" if prev else "isolated", ch), bold))
            i += 2
            continue
        nxt = i + 1 < n and chars[i + 1][0] in _FORMS and "final" in _FORMS[chars[i + 1][0]]
        forms = _FORMS[ch]
        dual = "initial" in forms
        if prev and nxt and dual:
            key = "medial"
        elif prev and "final" in forms:
            key = "final"
        elif nxt and dual:
            key = "initial"
        else:
            key = "isolated"
        out.append((forms.get(key, ch), bold))
        i += 1
    return out


def visual_order(chars):
    """يرتّب سطراً منطقياً (فقرة RTL) إلى ترتيب العرض من اليسار إلى اليمين."""
    shaped = shape_chars(chars)
    kinds = []
    for ch, _ in shaped:
        if _is_ar(ch):
            kinds.append("R")
        elif ch.isalnum() and ch.isascii():
            kinds.append("L")
        elif ch.isdigit():
            kinds.append("L")
        else:
            kinds.append("N")
    n = len(kinds)
    resolved = list(kinds)
    i = 0
    while i < n:
        if kinds[i] != "N":
            i += 1
            continue
        j = i
        while j < n and kinds[j] == "N":
            j += 1
        left = kinds[i - 1] if i > 0 else "R"
        right = kinds[j] if j < n else "R"
        value = left if left == right else "R"
        for k in range(i, j):
            resolved[k] = value
        i = j
    runs = []
    for idx, kind in enumerate(resolved):
        if runs and runs[-1][0] == kind:
            runs[-1][1].append(idx)
        else:
            runs.append([kind, [idx]])
    visual = []
    for kind, idxs in reversed(runs):
        if kind == "R":
            for k in reversed(idxs):
                ch, bold = shaped[k]
                visual.append((ch.translate(_MIRROR), bold))
        else:
            visual.extend(shaped[k] for k in idxs)
    return visual


def build_pdf(subject, sections, questions):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    import base64

    try:
        from naqi_fonts import BOLD_B64, REGULAR_B64
    except ImportError:
        # الملف naqi_fonts.py غير مرفوع: نستخدم خط DejaVu من النظام إن وُجد
        BOLD_B64 = REGULAR_B64 = None
        for name, candidates in (("NaqiR", ("DejaVuSans.ttf",)), ("NaqiB", ("DejaVuSans-Bold.ttf",))):
            for folder in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF"):
                path = Path(folder) / candidates[0]
                if path.exists() and name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(name, str(path)))
        if "NaqiR" not in pdfmetrics.getRegisteredFontNames():
            raise RuntimeError("ملف الخطوط naqi_fonts.py غير موجود في المستودع")

    for name, data in (("NaqiR", REGULAR_B64), ("NaqiB", BOLD_B64)):
        if data and name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, BytesIO(base64.b64decode(data))))

    width, height = A4
    margin = 52
    right = width - margin
    usable = width - 2 * margin
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    pdf.setTitle("NAQI")
    state = {"y": height - margin, "page": 1}

    def footer():
        pdf.setFont("NaqiR", 8)
        pdf.setFillColorRGB(.5, .5, .5)
        pdf.drawCentredString(width / 2, 28, f"NAQI - {state['page']}")
        pdf.setFillColorRGB(0, 0, 0)

    def ensure(space):
        if state["y"] - space < margin:
            footer()
            pdf.showPage()
            state["page"] += 1
            state["y"] = height - margin

    def tokens_of(text, bold_all=False):
        """كلمات منطقية؛ كل مصطلح إنجليزي بين قوسين كلمة واحدة لا تنقسم."""
        toks, cur = [], []
        for chunk, bold, _term in inline_parts(text):
            for part in re.split(r"( )", chunk):
                if part == " ":
                    if cur:
                        toks.append(cur)
                        cur = []
                elif part:
                    cur.extend((c, bold or bold_all) for c in part if c != "\u2060")
        if cur:
            toks.append(cur)
        return toks

    def tok_width(tok, size):
        return sum(pdfmetrics.stringWidth(ch, "NaqiB" if b else "NaqiR", size) for ch, b in shape_chars(tok))

    def wrap(text, size, max_w, bold_all=False):
        space = pdfmetrics.stringWidth(" ", "NaqiR", size)
        lines, cur, cur_w = [], [], 0.0
        for tok in tokens_of(text, bold_all):
            w = tok_width(tok, size)
            if w > max_w:  # كلمة أعرض من السطر: نقسمها اضطراراً
                if cur:
                    lines.append(cur)
                    cur, cur_w = [], 0.0
                piece, pw = [], 0.0
                for ch in tok:
                    cw = tok_width([ch], size)
                    if pw + cw > max_w and piece:
                        lines.append(piece)
                        piece, pw = [], 0.0
                    piece.append(ch)
                    pw += cw
                cur, cur_w = piece, pw
                continue
            add = w if not cur else w + space
            if cur and cur_w + add > max_w:
                lines.append(cur)
                cur, cur_w = list(tok), w
            else:
                if cur:
                    cur.append((" ", False))
                cur.extend(tok)
                cur_w += add
        if cur:
            lines.append(cur)
        return lines or [[]]

    def draw_line(chars, x_right, y, size):
        x = x_right
        visual = visual_order(chars)
        total = sum(pdfmetrics.stringWidth(ch, "NaqiB" if b else "NaqiR", size) for ch, b in visual)
        x = x_right - total
        group, group_bold = "", None
        for ch, b in visual:
            if group_bold is not None and b != group_bold:
                font = "NaqiB" if group_bold else "NaqiR"
                pdf.setFont(font, size)
                pdf.drawString(x, y, group)
                x += pdfmetrics.stringWidth(group, font, size)
                group = ""
            group_bold = b
            group += ch
        if group:
            font = "NaqiB" if group_bold else "NaqiR"
            pdf.setFont(font, size)
            pdf.drawString(x, y, group)

    def paragraph(text, size=13, bold=False, color=(0, 0, 0), after=6, indent=0, bullet=False):
        lead = size * 1.75
        lines = wrap(text, size, usable - indent - (14 if bullet else 0), bold)
        for k, line in enumerate(lines):
            ensure(lead)
            state["y"] -= lead
            pdf.setFillColorRGB(*color)
            if bullet and k == 0:
                pdf.setFont("NaqiR", size)
                pdf.drawRightString(right - indent, state["y"], "•")
            draw_line(line, right - indent - (14 if bullet else 0), state["y"], size)
        pdf.setFillColorRGB(0, 0, 0)
        state["y"] -= after

    def table(rows):
        cols = max(len(r) for r in rows)
        col_w = usable / cols
        size, pad = 11.5, 5
        lead = size * 1.6
        for r, row in enumerate(rows):
            cells = [wrap(row[c] if c < len(row) else "", size, col_w - 2 * pad, r == 0) for c in range(cols)]
            height_row = max(len(c) for c in cells) * lead + 2 * pad
            ensure(height_row)
            top = state["y"]
            for c in range(cols):
                x_right = right - c * col_w
                pdf.setStrokeColorRGB(.55, .62, .78)
                if r == 0:
                    pdf.setFillColorRGB(.86, .91, 1)
                    pdf.rect(x_right - col_w, top - height_row, col_w, height_row, stroke=1, fill=1)
                else:
                    pdf.rect(x_right - col_w, top - height_row, col_w, height_row, stroke=1, fill=0)
                pdf.setFillColorRGB(0, 0, 0)
                yy = top - pad
                for line in cells[c]:
                    yy -= lead * 0.85
                    draw_line(line, x_right - pad, yy, size)
                    yy -= lead * 0.15
            state["y"] = top - height_row
        state["y"] -= 10

    blue = (.12, .23, .54)
    paragraph("NAQI — نَقِيّ", 22, True, blue, 4)
    paragraph(subject or "تفريغ المحاضرة", 15, True, blue, 14)
    for sec in sections:
        ensure(60)
        paragraph(sec["title"], 14, True, blue, 0)
        state["y"] -= 4
        for kind, payload in sec["blocks"]:
            if kind == "table":
                table(payload)
            elif kind == "li":
                paragraph(payload, bullet=True, after=3, indent=8)
            else:
                paragraph(payload)
        state["y"] -= 6
    if questions:
        ensure(60)
        paragraph("الأسئلة المطروحة في المحاضرة", 14, True, blue, 8)
        for q in questions:
            paragraph(f'{q["text"]} ({q["time"]})', bold=True, after=2)
            paragraph(q["answer"], after=10)
    footer()
    pdf.save()
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=30, ttl=7200)
def build_export(kind, subject, payload):
    result = json.loads(payload)
    sub, sections, questions = export_sections({"subject": subject}, result)
    return build_docx(sub, sections, questions) if kind == "docx" else build_pdf(sub, sections, questions)


ENH_LIST = (
    '<div class="enh-list"><div><bdi dir="ltr">Noise Suppression</bdi> — كتم الضوضاء</div>'
    '<div><bdi dir="ltr">Noise Reduction</bdi> — تقليل الضوضاء</div>'
    '<div><bdi dir="ltr">Speech Enhancement</bdi> — تحسين الكلام</div></div>'
)


def _enhanced_body(job_id):
    job = JOBS.get(job_id)
    if not job:
        return
    state = job.get("enh")
    st.markdown('<div class="section-title">🎧 التسجيل المنقّى الكامل</div>', unsafe_allow_html=True)
    if state == "pending":
        st.info("جارٍ تجهيز التسجيل المنقّى... يظهر هنا تلقائياً خلال لحظات.")
        return
    path = enh_path(job, "clean")
    if state != "ready" or not path.exists():
        st.caption("لم يتوفر التسجيل المنقّى لهذا التحليل.")
        return
    data = path.read_bytes()
    st.audio(data, format="audio/mpeg")
    st.download_button("⬇ تنزيل التسجيل المنقّى", data, file_name="naqi_clean.mp3", mime="audio/mpeg", key=f"dl_clean_{job_id}")


def enhanced_section(job_id):
    job = JOBS.get(job_id)
    if not job or job.get("enh") in (None, "none") or job["status"] != "done":
        return
    if job.get("enh") == "pending":
        @st.fragment(run_every=3)
        def waiting():
            _enhanced_body(job_id)
            if (JOBS.get(job_id) or {}).get("enh") != "pending":
                st.rerun()
        waiting()
    else:
        _enhanced_body(job_id)


@st.fragment
def show_results(job_id):
    """عرض آمن: أي خطأ في بيانات قديمة أو ناقصة يظهر كرسالة، لا كانهيار للصفحة."""
    try:
        _render_results(job_id)
    except Exception as error:
        st.error("تعذّر عرض هذه النتيجة. اضغط «تحليل جديد» ثم ارفع التسجيل من جديد.")
        with st.expander("التفاصيل التقنية"):
            st.code(repr(error))


# ---------------- الصفحة ----------------
st.set_page_config(
    page_title="NAQI | تفريغ وتلخيص المحاضرات",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CSS, unsafe_allow_html=True)

st.components.v1.html(
    "<script>try{var d=window.parent.document;if(!window.parent.__naqiOnePlayer){window.parent.__naqiOnePlayer=1;"
    "d.addEventListener('play',function(e){d.querySelectorAll('audio').forEach(function(a){if(a!==e.target){a.pause();}});},true);}}"
    "catch(e){}</script>",
    height=0,
)

# إخفاء أزرار الإدارة (Manage app وغيرها) عن الجميع. تظهر لصاحبة المشروع فقط عند فتح الرابط بـ ?owner=<المفتاح>
# حيث المفتاح هو قيمة NAQI_OWNER_KEY المحفوظة في Secrets (لا تكتبيه في الكود).
try:
    _owner_key = os.environ.get("NAQI_OWNER_KEY") or st.secrets.get("NAQI_OWNER_KEY")
except Exception:
    _owner_key = None
if not (_owner_key and st.query_params.get("owner") == _owner_key):
    st.markdown(
        """<style>
[data-testid="manage-app-button"], [data-testid="stAppManageButton"], [class*="manageApp"], [class*="ManageApp"],
[class*="_terminalButton"], [class*="terminalButton"], [class*="_container_gzau3"], [class*="StatusWidget"],
[class*="viewerBadge"], [class*="_profileContainer"], [class*="_profilePreview"], iframe[title*="manage" i],
div[class*="stale-element-ui"] ~ a[href*="share.streamlit.io"], a[href*="share.streamlit.io"] { display: none !important; }
</style>""",
        unsafe_allow_html=True,
    )
st.markdown(HEADER, unsafe_allow_html=True)

def load_keys():
    """GEMINI_API_KEY، وبشكل اختياري GEMINI_API_KEY_2 … _6 أو GEMINI_API_KEYS مفصولة بفواصل (مفاتيح من مشاريع مختلفة)."""
    names = ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 7)] + ["GEMINI_API_KEYS"]
    found = []
    for name in names:
        value = os.environ.get(name)
        if not value:
            try:
                value = st.secrets.get(name)
            except Exception:
                value = None
        for part in str(value or "").split(","):
            part = part.strip()
            if part and part not in found:
                found.append(part)
    return found


api_keys = load_keys()
if not api_keys:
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


client = MultiClient([get_client(k) for k in api_keys])
JOBS = job_store()

def set_job_cookie(value):
    """يحفظ رقم المهمة في كوكي المتصفح (بدل الاعتماد على الرابط وحده) فتبقى النتيجة بعد التحديث."""
    age = 7200 if value else 0
    try:
        st.components.v1.html(
            "<script>try{window.parent.document.cookie='naqi_job=" + (value or "")
            + f"; max-age={age}; path=/; SameSite=Lax';" + "}catch(e){}</script>",
            height=0,
        )
    except Exception:
        pass


import hashlib


def parse_ids(raw):
    return [i for i in str(raw or "").split("-") if JOB_ID_RE.fullmatch(i)][:MAX_FILES]


try:
    cookie_raw = st.context.cookies.get("naqi_job")
except Exception:
    cookie_raw = None
if st.session_state.pop("clear_job", False):
    st.session_state["ignore_cookie"] = cookie_raw or ""
    st.session_state.pop("job_ids", None)
    st.session_state.pop("active_clip", None)
    if "job" in st.query_params:
        del st.query_params["job"]
    set_job_cookie(None)
    cookie_raw = None
if cookie_raw and cookie_raw == st.session_state.get("ignore_cookie"):
    cookie_raw = None  # الكوكي القديم يبقى في اتصال الصفحة الحالية رغم مسحه

url_raw = st.query_params.get("job")
job_ids = st.session_state.get("job_ids") or parse_ids(url_raw) or parse_ids(cookie_raw)
jobs_now = [j for j in (get_job(JOBS, i) for i in job_ids) if j is not None]
if (url_raw or cookie_raw) and not jobs_now:
    if url_raw:
        st.warning("هذه النتيجة لم تعد محفوظة (تُحذف بعد ساعتين أو عند إعادة تشغيل الخدمة). ارفع التسجيل من جديد.")
        del st.query_params["job"]
    set_job_cookie(None)  # كوكي قديم لنتيجة لم تعد موجودة


def remember_jobs(ids):
    st.session_state["job_ids"] = ids
    packed = "-".join(ids)
    st.query_params["job"] = packed  # الأرقام في الرابط تعيد النتائج بعد التحديث
    set_job_cookie(packed)


if jobs_now and "-".join(j["id"] for j in jobs_now) != (cookie_raw or ""):
    remember_jobs([j["id"] for j in jobs_now])


def file_info(audio_file):
    """بيانات الملف تُحسب مرة واحدة: الحجم والمدة وبصمة المحتوى (لكشف الملف المكرر)."""
    key = f"{audio_file.name}|{audio_file.size}"
    cache = st.session_state.setdefault("finfo", {})
    if key in cache:
        return cache[key]
    data = audio_file.getvalue()
    try:
        duration = get_audio_duration(data, audio_file.name)
    except Exception:
        duration = None
    cache[key] = {
        "key": key, "name": audio_file.name, "size_mb": len(data) / (1024 * 1024), "duration": duration,
        "fkey": hashlib.md5(data).hexdigest(),
    }
    return cache[key]


with st.container(key="upload_card"):
    st.markdown(UPLOAD_HEAD, unsafe_allow_html=True)
    # بلا فلتر للصيغ: نفحص الصيغة بأنفسنا ونُظهر رسالة واضحة (رفض Streamlit الصامت كان يخفي السبب)
    audio_files = st.file_uploader(
        "اختيار التسجيلات الصوتية", label_visibility="collapsed", accept_multiple_files=True
    )
    st.markdown(UPLOAD_FOOT, unsafe_allow_html=True)

subject = st.text_input("اسم المادة (اختياري)")

started = {j.get("fkey") for j in jobs_now if j.get("fkey")}
ready_files, seen, total_mb = [], set(), 0.0
for index, audio_file in enumerate(audio_files or []):
    suffix = Path(audio_file.name).suffix.lower()
    info = file_info(audio_file)
    duration_label = fmt(info["duration"]) if info["duration"] else "غير معروفة"
    name = html.escape(info["name"])
    meta = f'{info["size_mb"]:.1f} MB · {duration_label}'
    problem = None
    if index >= MAX_FILES:
        problem = f"تجاوزتَ الحد ({MAX_FILES} ملفات). سيُتجاهل هذا الملف."
    elif suffix not in MIME:
        problem = f"صيغة الملف ({suffix or 'غير معروفة'}) غير مدعومة. الصيغ المدعومة: {FORMATS_TEXT}"
    elif info["size_mb"] > MAX_MB:
        problem = f"حجم الملف يتجاوز الحد الأقصى ({MAX_MB} MB). قصّ التسجيل أو اضغطه."
    elif info["duration"] and info["duration"] > MAX_MINUTES * 60:
        problem = f"مدة التسجيل {fmt(info['duration'])} تتجاوز الحد الأقصى. اختر تسجيلاً أقصر."
    elif info["fkey"] in started:
        problem = "هذا الملف مرفوع ومحلَّل من قبل. اختر ملفاً آخر."
    elif info["fkey"] in seen:
        problem = "هذا الملف مرفوع أكثر من مرة في القائمة، سيُحلَّل مرة واحدة فقط. اختر ملفاً آخر."
    elif total_mb + info["size_mb"] > MAX_TOTAL_MB:
        problem = f"مجموع حجم الملفات يتجاوز {MAX_TOTAL_MB} MB. ارفع هذا الملف في دفعة لاحقة."
    if problem:
        st.markdown(
            f'<div class="file-chip"><span class="ok" style="color:#ffb347">⚠ {html.escape(problem)}</span>'
            f'🎵 <b>{name}</b> · {meta}</div>',
            unsafe_allow_html=True,
        )
        continue
    seen.add(info["fkey"])
    total_mb += info["size_mb"]
    ready_files.append((audio_file, suffix, info))
    st.markdown(
        f'<div class="file-chip"><span class="ok">✅ تم استلام الملف</span>🎵 <b>{name}</b> · {meta}</div>',
        unsafe_allow_html=True,
    )
    if suffix == ".wav" and info["size_mb"] > 15:
        st.info("ملف WAV غير مضغوط وحجمه كبير. تحويله إلى MP3 أو M4A قبل الرفع يجعل رفعه أسرع بعدة أضعاف.")

run_analysis = st.button(
    "💧 ابدأ تنقية المحاضرة" if len(ready_files) <= 1 else f"💧 ابدأ تنقية {len(ready_files)} محاضرات",
    type="primary", disabled=not ready_files,
)

if run_analysis and ready_files:
    st.session_state.pop("active_clip", None)
    ids = [j["id"] for j in jobs_now]
    for audio_file, suffix, info in ready_files:
        ids.append(start_job(
            JOBS, client, audio_file.getvalue(), audio_file.name, suffix, subject,
            info["duration"], fkey=info["fkey"],
        ))
    ids = ids[-MAX_FILES:]
    remember_jobs(ids)
    jobs_now = [JOBS[i] for i in ids if i in JOBS]


def show_job(job):
    try:
        if job["status"] == "running":
            job_status_panel(job["id"])
        else:
            show_results(job["id"])
            enhanced_section(job["id"])
    except Exception:
        import traceback

        st.error("تعذّر عرض هذه النتيجة. اضغط «تحليل جديد» أدناه ثم ارفع التسجيل من جديد.")
        with st.expander("التفاصيل التقنية"):
            st.code(traceback.format_exc())


if len(jobs_now) == 1:
    show_job(jobs_now[0])
elif jobs_now:
    labels = [f"{n + 1}. {j['name'][:20]}" for n, j in enumerate(jobs_now)]
    for tab, one in zip(st.tabs(labels), jobs_now):
        with tab:
            show_job(one)

def reset_all():
    st.session_state["clear_job"] = True


if jobs_now:
    st.button("🔄 تحليل جديد", key="new_analysis_all", on_click=reset_all)

# ---- نهاية الملف: إن لم ترَ هذا السطر في آخر الملف عندك فالملف مقطوع، أعد رفعه كاملاً ----
