import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI(title="Agios Georgios Sykousis AI Guide API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

# Ασφαλής επιλογή μόνο ανάμεσα σε μοντέλα κειμένου Llama
ACTIVE_MODEL = "llama-3.3-70b-versatile"
if client:
    try:
        available = [m.id for m in client.models.list().data]
        preferred = [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
        ]
        chosen = next((m for m in preferred if m in available), None)
        if chosen:
            ACTIVE_MODEL = chosen
    except Exception:
        pass

# Φόρτωση του οδηγού του χωριού (προαιρετικά ως υποβοήθηση)
sections = []
if os.path.exists("agios_georgios_info.pdf"):
    reader = PdfReader("agios_georgios_info.pdf")
    full_text = "\n".join([page.extract_text() or "" for page in reader.pages])
    raw_sections = [s.strip() for s in full_text.split("---") if len(s.strip()) > 40]
    if len(raw_sections) < 2:
        raw_sections = [
            full_text[i : i + 1200].strip()
            for i in range(0, len(full_text), 1000)
            if len(full_text[i : i + 1200].strip()) > 40
        ]
    sections = raw_sections

vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)) if sections else None
tfidf_matrix = vectorizer.fit_transform(sections) if sections else None

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {
        "status": "online",
        "village": "Agios Georgios Sykousis",
        "has_groq_key": bool(api_key),
        "active_model": ACTIVE_MODEL,
        "sections_loaded": len(sections),
    }

@app.post("/ask")
def ask_guide(req: QuestionRequest):
    if not client:
        raise HTTPException(status_code=500, detail="Λείπει το GROQ_API_KEY στον server.")
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Η ερώτηση είναι κενή.")

    try:
        context = ""
        if vectorizer is not None and tfidf_matrix is not None:
            q_vec = vectorizer.transform([req.question])
            scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
            top_k = min(3, len(sections))
            top_indices = np.argsort(scores)[::-1][:top_k]
            context = "\n\n---\n\n".join([sections[i] for i in top_indices])

        prompt = (
            "Είσαι ο «Αγιωργούσης», ο φιλόξενος ψηφιακός ξεναγός στην εφαρμογή περιήγησης για τον Άγιο Γεώργιο Συκούσης Χίου. "
            "Απάντησε στην ερώτηση του επισκέπτη στα Ελληνικά, ζεστά, καθαρά και περιεκτικά (3-5 προτάσεις). "
            "Αν η ερώτηση αφορά κάποιο από τα σημεία του χωριού που περιγράφονται παρακάτω, χρησιμοποίησε αυτές τις πληροφορίες. "
            "Αν η ερώτηση είναι γενική (π.χ. για τη Χίο, τη μαστίχα, την ιστορία, την παράδοση ή οποιοδήποτε άλλο θέμα), "
            "απάντησε ελεύθερα και έγκυρα από τις γενικές σου γνώσεις.\n\n"
            f"ΣΧΕΤΙΚΑ ΑΠΟΣΠΑΣΜΑΤΑ ΟΔΗΓΟΥ ΧΩΡΙΟΥ:\n{context}\n\n"
            f"ΕΡΩΤΗΣΗ ΕΠΙΣΚΕΠΤΗ: {req.question}"
        )

        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=ACTIVE_MODEL,
            temperature=0.4,
        )

        return {"answer": chat_completion.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
