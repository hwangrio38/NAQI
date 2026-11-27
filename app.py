"""نَقِيّ: تحويل تسجيل المحاضرة إلى مقاطع منظّمة وملخّصة."""
import json
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from google import genai

# ---------------- إعدادات التطبيق ----------------
MODEL = os.environ.get("NAQI_MODEL", "gemini-3.8-flash")
MAX_MB = 25
MAX_MINUTES = 60
MAX_RETRIES = 3
ALLOWED = ["mp3", "m4a", "wav"]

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
    """Read MP3/M4A/WAV duration using Mutagen."""
    from mutagen import File as MutagenFile

    suffix = Path(filename).suffix.lower() or ".mp3"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(audio_bytes)
            temp_path = temp.name
        media = MutagenFile(temp_path)
        if media is None or not getattr(media, "info", None):
            raise ValueError("تعذّر قراءة مدة الملف الصوتي. تأكدي من سلامة الملف وصيغته.")
        duration = getattr(media.info, "length", None)
        if duration is None or duration <= 0:
            raise ValueError("لم نتمكن من تحديد مدة التسجيل.")
        return float(duration)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def validate(data):
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("لم يُرجع النموذج قائمة مقاطع صالحة.")

    clean = []
    for seg in data["segments"]:
        try:
            start = int(seg["start"])
            end = int(seg["end"])
            raw_relevant = seg["relevant"]
            if not isinstance(raw_relevant, bool):
                continue
            relevant = raw_relevant
            confidence = float(seg.get("confidence", 0.5))
            summary = str(seg.get("summary", "")).strip()
        except (KeyError, TypeError, ValueError):
            continue

        if start < 0 or end <= start or end > MAX_MINUTES * 60:
            continue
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
            if 0 <= stamp <= MAX_MINUTES * 60 and question:
                questions.append({"time": stamp, "text": question})

    return sorted(clean, key=lambda x: x["start"]), sorted(
        questions, key=lambda x: x["time"]
    )


def is_temporary_api_error(error):
    message = str(error).lower()
    return any(code in message for code in (
        "429", "500", "502", "503", "504",
        "resource_exhausted", "unavailable", "internal",
        "deadline_exceeded", "temporarily",
    ))


def process(client, audio_bytes, suffix, subject, stage_callback=None):
    """ارفع الملف إلى Gemini ثم حلّله مع إعادة المحاولة للأخطاء المؤقتة فقط."""
    path = None
    uploaded = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            path = tmp.name

        if stage_callback:
            stage_callback("uploading")

        uploaded = client.files.upload(file=path)

        if stage_callback:
            stage_callback("analyzing")

        last_error = ""
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        PROMPT.format(subject=subject.strip() or "غير محددة"),
                        uploaded,
                    ],
                    config={"response_mime_type": "application/json"},
                )
                segments, questions = validate(json.loads(response.text))
                if stage_callback:
                    stage_callback("complete")
                return {
                    "status": "ok",
                    "segments": segments,
                    "questions": questions,
                }
            except Exception as error:
                last_error = str(error)
                if attempt >= MAX_RETRIES or not is_temporary_api_error(error):
                    break
                # تراجع أسي: 2 ثم 4 ثم 8 ثوانٍ، لتخفيف ضغط الطلبات المتكررة.
                time.sleep(2 ** (attempt + 1))

        return {
            "status": "error",
            "message": "تعذّرت معالجة التسجيل حالياً. يرجى المحاولة بعد قليل.",
            "detail": last_error,
        }
    except Exception as error:
        return {
            "status": "error",
            "message": "تعذّر رفع الملف أو الاتصال بخدمة التحليل.",
            "detail": str(error),
        }
    finally:
        # احذف النسخة المؤقتة من خادم Gemini بعد انتهاء المعالجة، إن أمكن.
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass
        if path and os.path.exists(path):
            os.remove(path)


# ---------------- إعداد الصفحة والتصميم ----------------
st.set_page_config(
    page_title="نَقِيّ | تفريغ وتلخيص المحاضرات",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root {
  --ink: #243b68;
  --muted: #60749a;
  --blue: #668ecb;
  --blue-dark: #3f5e9b;
  --pale: #edf1ff;
  --line: rgba(107, 139, 201, .28);
}
html, body, [class*="css"] {
  font-family: 'IBM Plex Sans Arabic', sans-serif;
}
.stApp {
  direction: rtl;
  text-align: right;
  background:
    radial-gradient(ellipse at 10% 8%, rgba(195, 211, 255, .58), transparent 32%),
    radial-gradient(ellipse at 92% 82%, rgba(193, 224, 241, .52), transparent 34%),
    linear-gradient(135deg, #f9f8ff 0%, #eef1ff 52%, #e9f3fb 100%);
  color: var(--ink);
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(255,255,255,.88), rgba(226,235,255,.92));
  border-left: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
.naqi-brand {
  text-align: center; padding: 1.1rem .6rem 1.4rem;
  border: 1px solid rgba(255,255,255,.9); border-radius: 26px;
  background: linear-gradient(145deg, rgba(255,255,255,.85), rgba(226,234,255,.55));
  box-shadow: 0 12px 35px rgba(69,91,145,.10);
  margin-bottom: 1.3rem;
}
.naqi-drop { font-size: 3.2rem; line-height: 1.2; }
.naqi-brand h1 { color: #344f86; font-size: 2.2rem; margin: .2rem 0 0; }
.naqi-brand p { color: #65799f; margin: .2rem 0 0; font-size: .9rem; }
.hero { text-align: center; padding: .6rem 0 1.2rem; }
.hero h1 { color: #304b7f; font-size: clamp(1.6rem, 3vw, 2.35rem); font-weight: 700; }
.hero p { color: #65799f; font-size: 1.1rem; }
.droplet-line { color: #7799d0; letter-spacing: 1.1rem; font-size: 1.3rem; }
.upload-card {
  border: 1.5px dashed rgba(103,139,204,.65);
  border-radius: 30px; padding: 2rem 1.2rem 1.5rem;
  background: linear-gradient(135deg, rgba(255,255,255,.88), rgba(225,235,255,.72));
  box-shadow: 0 18px 42px rgba(69,91,145,.12);
  text-align: center; margin: .5rem 0 1.2rem;
}
.upload-card h2 { color: #344f86; font-size: 1.5rem; margin: .25rem 0; }
.upload-card p { color: #7183a6; margin: .3rem 0; }
.drop-icon { font-size: 3.2rem; color: #6386c4; }
.format-pill {
  display: inline-block; padding: .25rem .8rem; margin: .45rem .2rem 0;
  border-radius: 99px; color: #425f99; background: rgba(206,219,249,.65);
  border: 1px solid rgba(111,143,201,.25); font-size: .85rem;
}
.status-card {
  border: 1px solid rgba(255,255,255,.95); border-radius: 26px;
  padding: 1.1rem 1.3rem; margin: 1rem 0;
  background: rgba(255,255,255,.76);
  box-shadow: 0 14px 36px rgba(69,91,145,.10);
}
.step-row { display:flex; align-items:center; justify-content:space-around; gap: .5rem; margin-top: .9rem; }
.step { text-align:center; color:#63779e; font-size:.92rem; flex:1; }
.step-icon {
  width:42px; height:42px; border-radius:50%; margin:0 auto .4rem;
  display:flex; align-items:center; justify-content:center;
  background:#e8efff; border:1px solid #c3d2f3; color:#496ba9; font-size:1.2rem;
}
.step-active .step-icon { background:#d7e7ff; border:2px solid #7296d0; }
.step-done .step-icon { background:#dcefe9; color:#287a68; border-color:#a7d1c4; }
div[data-testid="stFileUploader"] {
  border: 0; background: transparent; padding: .3rem;
}
div[data-testid="stFileUploader"] section {
  background: rgba(255,255,255,.68); border: 1px solid rgba(130,155,205,.28);
  border-radius: 18px;
}
div[data-testid="stTextInput"] input {
  border-radius: 14px; border-color: rgba(117,145,195,.38);
  background: rgba(255,255,255,.8);
}
.stButton > button[kind="primary"] {
  width:100%; border:0; border-radius:16px; min-height:3rem;
  color:white; font-weight:700;
  background: linear-gradient(100deg,#526fae,#6f9bcf);
  box-shadow: 0 8px 20px rgba(75,105,166,.22);
}
.stButton > button[kind="primary"]:hover { border:0; color:white; filter:brightness(1.05); }
.result-card {
  border:1px solid rgba(255,255,255,.95); border-radius:20px;
  background:rgba(255,255,255,.75); padding:1rem 1.2rem; margin:.6rem 0;
}
.small-note { color:#7788a9; font-size:.85rem; text-align:center; margin-top:1rem; }
hr { border-color: rgba(112,143,198,.2); }
</style>
""", unsafe_allow_html=True)

# الشريط الجانبي
with st.sidebar:
    st.markdown("""
    <div class="naqi-brand">
      <div class="naqi-drop">💧</div>
      <h1>نَقِيّ</h1>
      <p>NAQI · استمع، افهم، لخّص بنقاء</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### 🏠 الرئيسية")
    st.caption("حوّل تسجيلات المحاضرات إلى محتوى واضح ومنظّم.")
    st.markdown("---")
    st.caption("💧 نَقِيّ — لأن معرفتك تستحق الوضوح")

# العنوان
st.markdown("""
<div class="hero">
  <div class="droplet-line">◇　💧　◇</div>
  <h1>مساعدك الذكي لتفريغ المحاضرات وتلخيصها</h1>
  <p>حوّل تسجيلك الصوتي إلى محتوى منظّم ومفهوم بسهولة</p>
</div>
""", unsafe_allow_html=True)

# مفتاح Gemini
try:
    api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("مفتاح Gemini غير مضبوط. أضِف GEMINI_API_KEY في إعدادات Secrets في Streamlit.")
    st.stop()

client = genai.Client(api_key=api_key)

# بطاقة الرفع
st.markdown("""
<div class="upload-card">
  <div class="drop-icon">☁️ ↑</div>
  <h2>ارفع تسجيلك الصوتي هنا</h2>
  <p>اختر الملف من جهازك أو اسحبه إلى مساحة الرفع</p>
  <span class="format-pill">MP3</span>
  <span class="format-pill">WAV</span>
  <span class="format-pill">M4A</span>
</div>
""", unsafe_allow_html=True)

subject = st.text_input(
    "اسم المادة (اختياري)",
    placeholder="مثال: مقدمة في الذكاء الاصطناعي",
)
audio_file = st.file_uploader(
    "اختيار التسجيل الصوتي",
    type=ALLOWED,
    help=f"الصيغ المدعومة: MP3 وWAV وM4A. الحد الأقصى {MAX_MB} ميجابايت و{MAX_MINUTES} دقيقة.",
)

if audio_file:
    file_size_mb = len(audio_file.getvalue()) / (1024 * 1024)
    try:
        selected_duration = get_audio_duration(audio_file.getvalue(), audio_file.name)
        duration_label = fmt(selected_duration)
    except Exception:
        duration_label = "تعذّر تحديد المدة"
    st.caption(
        f"تم اختيار: **{audio_file.name}** · الحجم: **{file_size_mb:.1f} MB** "
        f"· المدة: **{duration_label}**"
    )
    if file_size_mb > MAX_MB:
        st.error(f"حجم الملف يتجاوز الحد الأقصى ({MAX_MB} MB).")
    else:
        st.success("تم استلام الملف. أدخل اسم المادة إن رغبت، ثم ابدأ التحليل.")

run_analysis = st.button(
    "💧 ابدأ تنقية المحاضرة",
    type="primary",
    disabled=not bool(audio_file) or (
        bool(audio_file) and len(audio_file.getvalue()) > MAX_MB * 1024 * 1024
    ),
)

if run_analysis and audio_file:
    audio_bytes = audio_file.getvalue()
    suffix = Path(audio_file.name).suffix.lower() or ".mp3"

    # التحقق من مدة التسجيل قبل رفعه إلى Gemini.
    try:
        audio_duration = get_audio_duration(audio_bytes, audio_file.name)
    except Exception as duration_error:
        st.error(str(duration_error))
        st.stop()

    if audio_duration > MAX_MINUTES * 60:
        st.error(
            f"مدة التسجيل {fmt(audio_duration)}، بينما الحد الأقصى في النسخة الحالية "
            f"هو {MAX_MINUTES} دقيقة. اختاري تسجيلاً أقصر."
        )
        st.stop()

    status_box = st.status("جاري تجهيز التسجيل...", expanded=True)
    progress = st.progress(0, text="تم استلام التسجيل")
    stage_text = st.empty()

    def update_stage(stage):
        if stage == "uploading":
            progress.progress(33, text="المرحلة 1 من 3: إرسال الملف إلى خدمة التحليل")
            stage_text.info("💧 المرحلة الأولى: تجهيز التسجيل وإرساله.")
            status_box.update(label="جاري رفع التسجيل إلى خدمة التحليل", state="running")
        elif stage == "analyzing":
            progress.progress(66, text="المرحلة 2 من 3: تحليل الصوت وتقسيمه")
            stage_text.info("🎧 المرحلة الثانية: Gemini يحلل الصوت ويقسّمه إلى مقاطع.")
            status_box.update(label="جاري تحليل التسجيل بواسطة Gemini", state="running")
        elif stage == "complete":
            progress.progress(100, text="المرحلة 3 من 3: اكتملت المعالجة")
            stage_text.success("✨ اكتملت المعالجة بنجاح.")
            status_box.update(label="اكتملت معالجة التسجيل", state="complete")

    with st.spinner("قد تستغرق معالجة المحاضرة عدة دقائق حسب مدتها والضغط على الخدمة..."):
        result = process(client, audio_bytes, suffix, subject, update_stage)

    st.session_state["result"] = result
    st.session_state["audio"] = audio_bytes
    st.session_state["audio_name"] = audio_file.name

    if result["status"] == "error":
        status_box.update(label="لم تكتمل المعالجة", state="error")
        progress.empty()
        stage_text.empty()
    st.rerun()

# ---------------- عرض النتائج ----------------
result = st.session_state.get("result")
if result:
    if result["status"] == "ok":
        st.markdown("---")
        st.subheader("💧 خلاصة محاضرتك")
        segments = result["segments"]
        show_all = st.toggle("اعرض المقاطع الجانبية أيضاً", value=False)
        visible = [item for item in segments if item["relevant"] or show_all]
        total_seconds = sum(item["end"] - item["start"] for item in segments)
        useful_seconds = sum(
            item["end"] - item["start"] for item in segments if item["relevant"]
        )
        c1, c2 = st.columns(2)
        c1.metric("مدة المقاطع المهمة", f"{useful_seconds // 60} دقيقة")
        c2.metric("مدة المقاطع التي حللها النموذج", f"{total_seconds // 60} دقيقة")
        if not subject.strip():
            st.info("لم يُكتب اسم المادة؛ قد يؤثر ذلك في دقة تصنيف المقاطع.")
        average_confidence = sum(x["confidence"] for x in segments) / len(segments)
        if average_confidence < 0.6:
            st.warning("درجة الثقة منخفضة؛ يُفضّل مراجعة المقاطع قبل الاعتماد على الملخص.")

        for item in visible:
            label = "مهم" if item["relevant"] else "جانبي"
            with st.expander(
                f"{'💧' if item['relevant'] else '◦'} {label}  |  "
                f"{fmt(item['start'])} – {fmt(item['end'])}",
                expanded=item["relevant"],
            ):
                st.write(item["summary"] or "لا يوجد ملخص لهذا المقطع.")
                st.caption(f"درجة الثقة: {item['confidence']:.0%}")
                st.audio(
                    st.session_state["audio"],
                    start_time=item["start"],
                )

        st.subheader("❓ الأسئلة المطروحة في المحاضرة")
        questions = result.get("questions", [])
        if not questions:
            st.write("لم تُرصد أسئلة في هذا التسجيل.")
        else:
            for question in questions:
                st.write(f"**{fmt(question['time'])}** — {question['text']}")
    else:
        st.error(result.get("message", "حدث خطأ غير متوقع."))
        with st.expander("التفاصيل التقنية"):
            st.code(result.get("detail", "لا توجد تفاصيل إضافية"))

st.markdown(
    '<div class="small-note">نَقِيّ · من التسجيل الطويل إلى خلاصة واضحة 💧</div>',
    unsafe_allow_html=True,
)
