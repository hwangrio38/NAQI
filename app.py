"""نَقِيّ (Naqiy): extract the relevant parts of a lecture recording.

Flow: upload audio -> AI transcribes + splits into segments + labels each
segment relevant/side-talk + summarizes -> fixed-rule validation -> show.
"""
import json
import os
import tempfile

import streamlit as st
from google import genai

# ---------- Settings (change here only) ----------
MODEL = os.environ.get("KHULASA_MODEL", "gemini-2.5-flash")  # check the current free model name
MAX_MB = 25            # fixed rule: file size limit
MAX_MINUTES = 90       # fixed rule: duration limit for the prototype
MAX_RETRIES = 2        # retries when the AI returns a bad format
ALLOWED = ["mp3", "m4a", "wav"]

# ---------- Prompt: role, context, task, constraints, format, examples ----------
PROMPT = """
ROLE: You are a teaching assistant for Arabic-speaking university students.
CONTEXT: The audio is a university lecture recorded by a student. The lecturer speaks
an Arabic dialect, often mixed with English terms. Subject: "{subject}".
TASK: Split the lecture into topic segments. For each segment decide if it is
RELEVANT to the subject (explanation, definition, example, exam hint, assignment)
or SIDE-TALK (jokes, attendance, small talk, unrelated stories, logistics noise).
Then write a short Arabic summary only for relevant segments.
CONSTRAINTS:
- Use only what is said in the audio. Never invent facts.
- Times are integer seconds from the start of the audio. start < end.
- Summary: at most 2 short Arabic sentences, plain Modern Standard Arabic.
- If you are unsure, set "relevant" to true and lower "confidence".
- Keep English technical terms in English letters (e.g. Machine Learning), even if the
  lecturer pronounces them with a dialect accent.
- If the audio is noisy, still do your best and lower "confidence". Never refuse.
- Also list every question asked to the class (by students or the lecturer) with its time.
FORMAT: return ONLY valid JSON, no extra text:
{{"segments": [{{"start": 0, "end": 60, "relevant": true, "confidence": 0.9, "summary": "..."}}],
 "questions": [{{"time": 120, "text": "..."}}]}}
EXAMPLES:
{{"start": 0, "end": 95, "relevant": false, "confidence": 0.9, "summary": ""}}   <- greetings and jokes
{{"start": 95, "end": 410, "relevant": true, "confidence": 0.85, "summary": "تعريف التعلم الآلي وأنواعه الثلاثة."}}
"""


def fmt(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def validate(data):
    """Fixed-rule safety layer: reject bad structure, clean bad values."""
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("missing 'segments' list")
    clean = []
    for seg in data["segments"]:
        try:
            start, end = int(seg["start"]), int(seg["end"])
            relevant = bool(seg["relevant"])
            confidence = float(seg.get("confidence", 0.5))
            summary = str(seg.get("summary", "")).strip()
        except (KeyError, TypeError, ValueError):
            continue  # drop a broken segment instead of crashing
        if start < 0 or end <= start or end > MAX_MINUTES * 60:
            continue
        if relevant and not summary:
            continue  # a relevant segment must have a summary
        clean.append({"start": start, "end": end, "relevant": relevant,
                      "confidence": min(max(confidence, 0.0), 1.0),
                      "summary": summary})
    if not clean:
        raise ValueError("no valid segments")
    questions = []
    for q in data.get("questions", []) if isinstance(data.get("questions", []), list) else []:
        try:
            t, text = int(q["time"]), str(q["text"]).strip()
        except (KeyError, TypeError, ValueError):
            continue  # questions are optional: skip broken ones
        if 0 <= t <= MAX_MINUTES * 60 and text:
            questions.append({"time": t, "text": text})
    return sorted(clean, key=lambda s: s["start"]), sorted(questions, key=lambda q: q["time"])


def process(client, audio_bytes, suffix, subject):
    """Returns {"status": "ok", "segments": [...]} or {"status": "error", ...} (the AI contract)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        uploaded = client.files.upload(file=path)
        last_error = ""
        for _ in range(MAX_RETRIES + 1):
            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=[PROMPT.format(subject=subject or "unknown"), uploaded],
                    config={"response_mime_type": "application/json"},
                )
                segments, questions = validate(json.loads(resp.text))
                return {"status": "ok", "segments": segments, "questions": questions}
            except Exception as e:  # bad JSON, bad values, or API error -> retry
                last_error = str(e)
        return {"status": "error", "message": "تعذّرت المعالجة، حاول مرة أخرى", "retry": True,
                "detail": last_error}
    finally:
        os.remove(path)  # privacy: do not keep the recording


# ---------- UI (3 screens: setup, processing, results) ----------
st.set_page_config(page_title="نَقِيّ", page_icon="🎧", layout="centered")
st.markdown("""<style>
body, .stApp {direction: rtl; text-align: right;}
/* each paragraph decides its own direction, so Arabic + English mix reads correctly */
.stMarkdown p, .stMarkdown li, [data-testid="stExpander"] p {unicode-bidi: plaintext;}
</style>""", unsafe_allow_html=True)
st.title("🎧 نَقِيّ")
st.caption("ارفع تسجيل محاضرتك واحصل على الأجزاء المتعلقة بالدرس فقط.")

api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)
if not api_key:
    st.error("مفتاح GEMINI_API_KEY غير مضبوط. راجع ملف README.")
    st.stop()
client = genai.Client(api_key=api_key)

subject = st.text_input("اسم المادة", placeholder="مثال: مقدمة في الذكاء الاصطناعي")
file = st.file_uploader("ملف التسجيل", type=ALLOWED)

if file and st.button("استخرج الأجزاء المهمة", type="primary"):
    data = file.getvalue()
    if len(data) > MAX_MB * 1024 * 1024:
        st.error(f"الملف أكبر من {MAX_MB} ميجابايت. قصّ التسجيل أو اضغطه.")
    else:
        with st.spinner("جاري التفريغ والتحليل... قد يستغرق دقائق"):
            st.session_state["result"] = process(client, data, "." + file.name.split(".")[-1], subject)
            st.session_state["audio"] = data

result = st.session_state.get("result")
if result:
    if result["status"] == "error":
        st.error(result["message"])
        st.caption("تفاصيل تقنية: " + result.get("detail", ""))
    else:
        segs = result["segments"]
        show_all = st.toggle("اعرض كل المقاطع (بما فيها الجانبية)", value=False)
        shown = [s for s in segs if s["relevant"] or show_all]
        total = sum(s["end"] - s["start"] for s in segs)
        useful = sum(s["end"] - s["start"] for s in segs if s["relevant"])
        st.success(f"المقاطع المهمة تمثل {useful // 60} دقيقة من أصل {total // 60} دقيقة.")
        if not subject:
            st.info("لم تكتب اسم المادة، لذلك قد يكون التصنيف أقل دقة.")
        avg_conf = sum(s["confidence"] for s in segs) / len(segs)
        if avg_conf < 0.6:
            st.warning("جودة الصوت أو وضوح الكلام منخفض، فالنتائج أقل دقة. راجع المقاطع قبل الاعتماد عليها.")
        for s in shown:
            label = "✅ مهم" if s["relevant"] else "⚪ جانبي"
            with st.expander(f"{label} | {fmt(s['start'])} - {fmt(s['end'])}", expanded=s["relevant"]):
                st.write(s["summary"] or "—")
                st.caption(f"الثقة: {s['confidence']:.0%}")
                st.audio(st.session_state["audio"], start_time=s["start"])
        questions = result.get("questions", [])
        st.subheader("❓ الأسئلة المطروحة في المحاضرة")
        if not questions:
            st.write("لم تُرصد أسئلة في هذا التسجيل.")
        for q in questions:
            st.write(f"**{fmt(q['time'])}** — {q['text']}")
