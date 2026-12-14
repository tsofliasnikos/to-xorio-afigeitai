import os
import re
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
allow_origins=[""],
allow_methods=[""],
allow_headers=["*"],
)

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
raise RuntimeError("Λείπει το GROQ_API_KEY από τις ρυθμίσεις περιβάλλοντος!")

client = Groq(api_key=api_key)
