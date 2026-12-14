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
if not api_key:
    raise RuntimeError("Λείπει το GROQ_API_KEY από τις ρυθμίσεις περιβάλλοντος!")

client = Groq(api_key=api_key)

# Διάβασμα του PDF
reader = PdfReader("agios_georgios_info.pdf")
full_text = "\n".join([page.extract_text() or "" for page in reader.pages])

# Χωρισμός ανά ενότητα (με βάση το "---" που βάλαμε στο έγγραφο)
sections = [s.strip() for s in full_text.split("---") if len(s.strip()) > 40]

# Ελαφρύς ελληνικός analyzer (πιάνει ρίζες λέξεων & χαρακτήρες ώστε να βρίσκει πτώσεις)
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
tfidf_matrix = vectorizer.fit_transform(sections)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {"status": "online", "village": "Agios Georgios Sykousis", "sections_loaded": len(sections)}

@app.post("/ask")
def ask_guide(req: QuestionRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Η ερώτηση είναι κενή.")

    # Εύρεση των 3 πιο σχετικών ενοτήτων από το PDF
    q_vec = vectorizer.transform([req.question])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:3]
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
