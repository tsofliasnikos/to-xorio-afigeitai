import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

app = FastAPI(title="Agios Georgios Sykousis RAG API")

# Επιτρέπει στη Unity (Android / Editor / WebGL) να επικοινωνεί ελεύθερα με το API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Έλεγχος κλειδιού Groq
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("Λείπει το GROQ_API_KEY από τις ρυθμίσεις περιβάλλοντος!")

# Μοντέλο Llama 3.1 μέσω Groq
llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.1-8b-instant",
    temperature=0.2  # Χαμηλή θερμοκρασία για πιστές απαντήσεις χωρίς εφευρέσεις
)

# Αυτόματη φόρτωση του PDF κατά την εκκίνηση του server
PDF_PATH = "agios_georgios_info.pdf"
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# Κόψιμο σε μεγάλα κομμάτια ώστε κάθε σημείο ενδιαφέροντος να μένει ενιαίο
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1600,
    chunk_overlap=300
)
splits = text_splitter.split_documents(docs)

# Πολυγλωσσικό μοντέλο embeddings που κατανοεί άριστα τα Ελληνικά
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {"status": "online", "village": "Agios Georgios Sykousis"}

@app.post("/ask")
def ask_guide(req: QuestionRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Η ερώτηση είναι κενή.")

    # Αναζήτηση των 4 πιο σχετικών ενοτήτων από το PDF
    relevant_docs = retriever.invoke(req.question)
    context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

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

    response = llm.invoke(prompt)
    return {"answer": response.content}
