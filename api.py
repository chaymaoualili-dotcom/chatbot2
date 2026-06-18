import os
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

app = FastAPI(title="BlaDino - L'Assistant KenzBladi", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("⏳ Connexion à la base de connaissances KenzBladi...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
print("✅ Base vectorielle chargée. BlaDino est prêt à répondre !")

class FormatQuestion(BaseModel):
    question: str

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1"

def generer_reponse_llm(question, contexte):
    prompt = f"""Tu es BlaDino, l'assistant virtuel expert du patrimoine marocain pour la plateforme KenzBladi.
Réponds toujours en français, de manière chaleureuse, polie et professionnelle.
Utilise les informations du CONTEXTE ci-dessous pour répondre à la question de l'utilisateur.
Si le contexte ne contient pas l'information demandée, dis poliment que tu n'as pas cette information dans le catalogue actuel, sans inventer de réponse.
Ne mentionne pas le mot "contexte" dans ta réponse, parle naturellement.

CONTEXTE :
{contexte}

QUESTION DE L'UTILISATEUR :
{question}

RÉPONSE DE BLADINO :"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7
                }
            },
            timeout=300
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except requests.exceptions.RequestException as e:
        return f"Désolé, je rencontre un problème technique pour générer une réponse (LLM indisponible : {e})."

@app.post("/api/chat")
def repondre_au_client(donnees: FormatQuestion):
    try:
        question_utilisateur = donnees.question

        resultats = db.similarity_search(question_utilisateur, k=3)

        if len(resultats) > 0:
            contexte = "\n\n".join([doc.page_content for doc in resultats])
        else:
            contexte = "Aucune information trouvée dans le catalogue."

        reponse_ia = generer_reponse_llm(question_utilisateur, contexte)

        return {"reponse": reponse_ia}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def index():
    return {"status": "En ligne", "application": "BlaDino Chatbot Server"}