# NAQI — نَقِيّ

**NAQI** is an Arabic AI web app that cleans university lecture recordings:
it separates real lecture content from side-talk, transcribes each segment
into Modern Standard Arabic, lists the questions asked with their answers,
and lets students replay any part from its timestamp.

**نَقِيّ** تطبيق ذكاء اصطناعي يحوّل تسجيلات المحاضرات الجامعية إلى مادة مذاكرة نقيّة:
يفصل الحديث الجانبي عن المحاضرة، ويفرّغ كل مقطع بالعربية الفصحى، ويستخرج الأسئلة وإجاباتها.

🔗 **Live demo / التطبيق:** [https://naqi-notes.streamlit.app/]

## What it does / ماذا يفعل
- Upload a lecture recording (Arabic dialect + English medical terms), up to 3 hours / 100 MB
- Splits it into segments and classifies each one: lecture vs side-talk
- Structured Modern Standard Arabic transcript per segment, with terms written as (English: Arabic)
- Medical terminology dictionary that fixes common spelling and translation errors
- Questions list with answers and a short audio clip for each question
- Audio cleanup: noise suppression, noise reduction, speech enhancement
- A cleaned full recording without side-talk
- Export the transcript to Word or PDF (right-to-left, tables and bullet points preserved)
- Fast parallel analysis with a live progress bar and automatic queueing for many users
- Results survive a page refresh

## Tech
Python · Streamlit · Google Gemini · FFmpeg · python-docx · ReportLab

## Built for
"Shira AI in Arabic" hackathon (شراع للذكاء الاصطناعي بالعربي).

## Run locally
    pip install -r requirements.txt
    export GEMINI_API_KEY="your-key"
    streamlit run app.py

## Files
- `app.py` — the application
- `naqi_fonts.py` — embedded fonts for PDF export
- `requirements.txt` — dependencies
- `.streamlit/config.toml` — theme and upload limit

## Limitations
- Free-tier Gemini quota can be busy at peak times, so analysis may take longer
- Results are kept for about 2 hours, with no user accounts yet
- Tested mainly on medical lectures; other dialects and subjects need more testing
