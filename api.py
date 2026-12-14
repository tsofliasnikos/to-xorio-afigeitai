import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI(title="Agios Georgios Sykousis RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

# Διάβασμα του PDF με ασφαλή διαχωρισμό σε κομμάτια
reader = PdfReader("agios_georgios_info.pdf")
full_text = "\n".join([page.extract_text() or "" for page in reader.pages])

raw_sections = [s.strip() for s in full_text.split("---") if len(s.strip()) > 40]
if len(raw_sections) < 2:
    # Εναλλακτικός χωρισμός ανά ~1200 χαρακτήρες αν δεν διαβάστηκαν τα "---"
    chunk_size = 1200
    raw_sections = [
        full_text[i : i + chunk_size].strip()
        for i in range(0, len(full_text), 1000)
        if len(full_text[i : i + chunk_size].strip()) > 40
    ]

sections = raw_sections if raw_sections else ["Δεν βρέθηκε κείμενο στο PDF."]

vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
tfidf_matrix = vectorizer.fit_transform(sections)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {
        "status": "online",
        "village": "Agios Georgios Sykousis",
        "has_groq_key": bool(api_key),
        "sections_loaded": len(sections),
    }

@app.post("/ask")
def ask_guide(req: QuestionRequest):
    if not client:
        raise HTTPException(status_code=500, detail="Λείπει το GROQ_API_KEY στον server.")
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Η ερώτηση είναι κενή.")

    try:
        q_vec = vectorizer.transform([req.question])
        scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
        top_k = min(3, len(sections))
        top_indices = np.argsort(scores)[::-1][:top_k]
        context = "\n\n---\n\n".join([sections[i] for i in top_indices])

        prompt = (
            "Είσαι ο «Αγιωργούσης», ο φιλόξενος ψηφιακός ξεναγός στην εφαρμογή περιήγησης για τον Άγιο Γεώργιο Συκούσης Χίου. "
            "Απάντησε στην ερώτηση του επισκέπτη στα Ελληνικά, ζεστά, καθαρά και περιεκτικά (3-5 προτάσεις), "
            "βασιζόμενος ΑΠΟΚΛΕΙΣΤΙΚΑ στις παρακάτω πληροφορίες του οδηγού. "
            "Μην επινοείς ιστορικά στοιχεία που δεν αναφέρονται στο κείμενο. "
            "Αν η απάντηση δεν υπάρχει στις πληροφορίες, πες ευγενικά: "
            "«Δεν έχω αυτή την πληροφορία στον οδηγό μου, αλλά μπορείς να με ρωτήσεις για οποιοδήποτε από τα 11 σημεία του χωριού μας!»\n\n"
            f"ΠΛΗΡΟΦΟΡΙΕΣ ΟΔΗΓΟΥ:\n{context}\n\n"
            f"ΕΡΩΤΗΣΗ ΕΠΙΣΚΕΠΤΗ: {req.question}"
        )

        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant",
            temperature=0.2,
        )

        return {"answer": chat_completion.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
