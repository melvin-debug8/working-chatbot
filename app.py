"""
AI Placement Analyzer - Simple Chatbot (Streamlit)
Answers ONLY from the uploaded resume and job description.
If it can't find evidence, it says "Not enough context" instead of guessing.
"""

import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------
# 1. Skill dictionary (skill -> words/synonyms that count as a match)
# ---------------------------------------------------------------
SKILLS = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "JavaScript": ["javascript", "js"],
    "HTML": ["html"],
    "CSS": ["css"],
    "React": ["react", "reactjs"],
    "SQL": ["sql", "mysql", "postgresql", "sqlite"],
    "MongoDB": ["mongodb", "mongo"],
    "REST APIs": ["rest", "api", "apis", "web services"],
    "FastAPI": ["fastapi"],
    "Django": ["django"],
    "Flask": ["flask"],
    "Git": ["git", "github"],
    "Machine Learning": ["machine learning", "ml", "scikit-learn", "sklearn"],
    "Deep Learning": ["deep learning", "tensorflow", "pytorch", "keras"],
    "Data Analysis": ["data analysis", "pandas", "numpy", "excel"],
    "NLP": ["nlp", "natural language processing"],
    "Cloud": ["aws", "azure", "gcp", "cloud"],
    "Docker": ["docker", "container"],
    "Linux": ["linux", "unix"],
    "Communication": ["communication", "presentation"],
    "Teamwork": ["teamwork", "team player", "collaboration"],
    "Problem Solving": ["problem solving", "problem-solving", "dsa", "data structures"],
}

ROADMAP_TIME = {  # rough learning time for the roadmap
    "Python": "3 weeks", "Java": "4 weeks", "C++": "4 weeks", "JavaScript": "3 weeks",
    "HTML": "1 week", "CSS": "1 week", "React": "3 weeks", "SQL": "2 weeks",
    "MongoDB": "1 week", "REST APIs": "2 weeks", "FastAPI": "1 week", "Django": "3 weeks",
    "Flask": "1 week", "Git": "1 week", "Machine Learning": "6 weeks",
    "Deep Learning": "6 weeks", "Data Analysis": "3 weeks", "NLP": "4 weeks",
    "Cloud": "4 weeks", "Docker": "1 week", "Linux": "2 weeks",
    "Communication": "ongoing", "Teamwork": "ongoing", "Problem Solving": "ongoing",
}

MIN_SIMILARITY = 0.12  # below this, the bot refuses to answer (wrong-retrieval fallback)


# ---------------------------------------------------------------
# 2. Reading files
# ---------------------------------------------------------------
def read_file(uploaded):
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(uploaded)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        # A .docx file is a zip; the text lives in word/document.xml
        import zipfile
        import xml.etree.ElementTree as ET
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(uploaded) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        paragraphs = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
        return "\n".join(paragraphs)
    return uploaded.read().decode("utf-8", errors="ignore")


def split_lines(text):
    """Break text into short, meaningful lines (our 'chunks')."""
    parts = re.split(r"\n+|[•●▪]|(?<=[.!?])\s+", text)
    parts = [p.strip().lstrip("-–* ").strip() for p in parts]
    return [p for p in parts if len(p) > 3]


# ---------------------------------------------------------------
# 3. Skill matching
# ---------------------------------------------------------------
def has_word(text, word):
    return re.search(r"(?<![a-z0-9+])" + re.escape(word) + r"(?![a-z0-9+])", text.lower()) is not None


def find_skills(text):
    return {skill for skill, words in SKILLS.items() if any(has_word(text, w) for w in words)}


def evidence_line(lines, skill):
    for line in lines:
        if any(has_word(line, w) for w in SKILLS[skill]):
            return line
    return None


def analyze(resume_text, jd_text):
    resume_lines, jd_lines = split_lines(resume_text), split_lines(jd_text)
    jd_skills = find_skills(jd_text)
    resume_skills = find_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)
    score = round(100 * len(matched) / len(jd_skills)) if jd_skills else 0
    return {
        "resume_lines": resume_lines,
        "jd_lines": jd_lines,
        "jd_skills": sorted(jd_skills),
        "matched": matched,
        "missing": missing,
        "extra": sorted(resume_skills - jd_skills),
        "score": score,
    }


# ---------------------------------------------------------------
# 4. Retrieval (simple RAG: find the most relevant lines)
# ---------------------------------------------------------------
def retrieve(question, lines, top_k=3):
    if not lines:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(lines + [question])
    except ValueError:  # question had only stop-words
        return []
    scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
    ranked = sorted(zip(scores, lines), reverse=True)[:top_k]
    return [(round(float(s), 2), line) for s, line in ranked if s >= MIN_SIMILARITY]


# ---------------------------------------------------------------
# 5. Chatbot brain
# ---------------------------------------------------------------
def answer(question, data):
    q = question.lower()

    if any(w in q for w in ["score", "match", "fit", "how good"]):
        return (f"**Match score: {data['score']}%**\n\n"
                f"The job asks for {len(data['jd_skills'])} skills I recognise; "
                f"your resume shows {len(data['matched'])} of them.\n\n"
                f"✅ Matched: {', '.join(data['matched']) or 'none'}\n\n"
                f"❌ Missing: {', '.join(data['missing']) or 'none'}")

    if any(w in q for w in ["missing", "gap", "lack", "improve", "weak"]):
        if not data["missing"]:
            return "Your resume covers every skill I found in the job description. 🎉"
        out = "**Skills the job asks for that I could not find in your resume:**\n"
        for s in data["missing"]:
            out += f"\n- **{s}** — JD says: _\"{evidence_line(data['jd_lines'], s)}\"_"
        return out

    if any(w in q for w in ["matched", "have", "strength", "strong"]):
        if not data["matched"]:
            return "I couldn't find any job skills in your resume."
        out = "**Skills you already have (with proof from your resume):**\n"
        for s in data["matched"]:
            out += f"\n- **{s}** — Resume: _\"{evidence_line(data['resume_lines'], s)}\"_"
        return out

    if any(w in q for w in ["roadmap", "plan", "learn", "study"]):
        if not data["missing"]:
            return "No gaps found, so no roadmap needed. Focus on practising interviews!"
        out = "**Your learning roadmap (technical skills first):**\n"
        soft = {"Communication", "Teamwork", "Problem Solving"}
        ordered = [s for s in data["missing"] if s not in soft] + [s for s in data["missing"] if s in soft]
        for i, s in enumerate(ordered, 1):
            time = ROADMAP_TIME.get(s, "2 weeks")
            out += f"\n{i}. **{s}** — " + ("practise regularly" if time == "ongoing" else f"about {time}")
        return out

    if any(w in q for w in ["interview", "question"]):
        skills = data["jd_skills"] or ["your projects"]
        out = "**Likely interview questions for this role:**\n"
        for s in skills[:6]:
            if s in data["matched"]:
                out += f"\n- You mention {s}. Explain a project where you used it."
            else:
                out += f"\n- This role needs {s}. What do you know about it?"
        out += "\n- Tell me about yourself and why you fit this role."
        return out

    # Free question -> retrieve evidence from both documents
    hits_resume = retrieve(question, data["resume_lines"])
    hits_jd = retrieve(question, data["jd_lines"])
    if not hits_resume and not hits_jd:
        return ("⚠️ **Not enough context.** I couldn't find anything about that in your resume "
                "or the job description, so I won't guess.\n\n"
                "Try: *match score*, *missing skills*, *my strengths*, *roadmap*, *interview questions*.")
    out = "Here's what I found in your documents:\n"
    for score, line in hits_resume:
        out += f"\n- 📄 Resume (confidence {score}): _\"{line}\"_"
    for score, line in hits_jd:
        out += f"\n- 💼 Job description (confidence {score}): _\"{line}\"_"
    return out


# ---------------------------------------------------------------
# 6. Streamlit page
# ---------------------------------------------------------------
st.set_page_config(page_title="AI Placement Analyzer", page_icon="🎯")
st.title("🎯 AI Placement Analyzer")
st.caption("A chatbot that answers only from your resume and job description — no guessing.")

with st.sidebar:
    st.header("1. Your documents")
    resume_file = st.file_uploader("Upload resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"])
    jd_text = st.text_area("Paste the job description", height=220)
    if st.button("Analyze", type="primary"):
        if resume_file and jd_text.strip():
            st.session_state.data = analyze(read_file(resume_file), jd_text)
            st.session_state.messages = [{
                "role": "assistant",
                "content": "Done! Ask me about your **match score**, **missing skills**, "
                           "**strengths**, a **roadmap** or **interview questions**.",
            }]
        else:
            st.warning("Please upload a resume and paste a job description.")

if "data" not in st.session_state:
    st.info("👈 Upload your resume and paste a job description to start.")
    st.stop()

data = st.session_state.data
col1, col2, col3 = st.columns(3)
col1.metric("Match score", f"{data['score']}%")
col2.metric("Matched skills", len(data["matched"]))
col3.metric("Missing skills", len(data["missing"]))

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask about your resume and this job..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    reply = answer(question, data)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
