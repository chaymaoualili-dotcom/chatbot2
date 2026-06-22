import os
import re
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0  # résultats reproductibles

app = FastAPI(title="BlaDino - L'Assistant KenzBladi", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("⏳ Connexion à la base de connaissances KenzBladi...")
# IMPORTANT : modèle multilingue (FR/EN/AR) au lieu du modèle anglophone all-MiniLM-L6-v2.
# ⚠️ Si tu changes ce modèle, il FAUT recréer la base ChromaDB (voir rag_engine.py),
# sinon les vecteurs stockés (créés avec l'ancien modèle) ne seront plus comparables
# aux vecteurs des nouvelles questions (créés avec le nouveau modèle).
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
print("✅ Base vectorielle chargée. BlaDino est prêt à répondre !")

class FormatQuestion(BaseModel):
    question: str
    niveau: str = "generaliste"  # "generaliste" | "specialiste" | "expert"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1"

# Consignes spécifiques à chaque niveau de réponse demandé par le cahier des charges
CONSIGNES_NIVEAU = {
    "generaliste": """Adresse-toi à un visiteur grand public qui découvre le patrimoine marocain pour la première fois.
- Utilise un vocabulaire simple, accessible, sans jargon technique.
- Reste synthétique : 2 à 4 phrases maximum.
- Privilégie une présentation chaleureuse, vivante et invitante, comme pour donner envie de découvrir le produit/lieu.
- Évite les détails trop précis (dates exactes, chiffres techniques, terminologie spécialisée).""",

    "specialiste": """Adresse-toi à une personne déjà familière du patrimoine marocain (guide touristique, étudiant, professionnel du secteur).
- Utilise un vocabulaire un peu plus technique et précis (terminologie du domaine : artisanat, tourisme, terroir...).
- Développe davantage : contexte, caractéristiques, particularités régionales.
- Tu peux citer des éléments factuels présents dans le contexte (région, saisonnalité, technique de fabrication, etc.).
- Réponse de longueur moyenne (un petit paragraphe structuré).""",

    "expert": """Adresse-toi à un expert ou chercheur du patrimoine marocain qui attend une réponse exhaustive et rigoureuse.
- Utilise un vocabulaire technique et précis, sans simplification excessive.
- Donne le maximum de détails factuels disponibles dans le contexte (origine, caractéristiques précises, données chiffrées, spécificités régionales, méthodes traditionnelles...).
- Structure ta réponse si nécessaire (plusieurs aspects abordés).
- Si une nuance ou une limite existe dans les informations disponibles, mentionne-la honnêtement plutôt que de généraliser.""",
}

# ----------------------------------------------------------------------------
# DÉTECTION DE LA LANGUE DE LA QUESTION (français / anglais / arabe / darija)
# ----------------------------------------------------------------------------
# Quelques marqueurs typiques du darija pour le distinguer de l'arabe standard
# (la darija n'a pas de code de langue fiable détecté par les librairies classiques)
MOTS_DARIJA_ARABE = [
    "واش", "بغيت", "شنو", "كيفاش", "عافاك", "بزاف", "دابا", "غادي",
    "كاين", "كاينة", "ماشي", "زوين", "زوينة", "حنا", "نتا", "نتي",
    "راه", "علاش", "فين", "كيداير", "ديال", "ديالي", "بحال",
]
MOTS_DARIJA_LATIN = [
    "wach", "bghit", "bghiti", "chno", "kifach", "3afak", "3afek", "bezaf",
    "daba", "ghadi", "kayn", "kayna", "machi", "zwin", "zwina", "hna",
    "nta", "nti", "rah", "dyal", "dyali", "labas", "mzyan", "mzyana",
    "wa9t", "khoya", "wakha", "safi",
]

# langdetect est peu fiable sur les phrases courtes (ex: "do you have olive oil ?"
# est détecté comme portugais !). On utilise donc d'abord des mots-clés FR/EN
# typiques, et langdetect seulement en dernier recours si aucun mot-clé ne matche.
MOTS_ANGLAIS = {
    "the", "is", "are", "you", "do", "does", "have", "has", "what", "where",
    "which", "who", "when", "why", "how", "can", "could", "please", "want",
    "need", "show", "tell", "me", "your", "my", "products", "product",
    "available", "there", "any", "some", "with", "made", "from", "of", "and", "or",
}
MOTS_FRANCAIS = {
    "vous", "avez", "est", "sont", "le", "la", "les", "des", "un", "une",
    "où", "ou", "pouvez", "je", "voudrais", "qu", "quel", "quelle", "quels",
    "quelles", "avoir", "votre", "produits", "produit", "comment", "de",
    "du", "en", "dans", "avec", "pour", "quoi", "y", "il", "elle",
}

def detecter_langue(texte: str) -> str:
    """Retourne 'francais', 'anglais', 'arabe' ou 'darija'."""
    texte_lower = texte.lower()

    # 1. Darija écrite en alphabet latin / arabizi (ex: "wach 3andkom rosa dyal dades")
    a_arabizi = bool(re.search(r'[a-z]+[2357]+[a-z]*', texte_lower)) or \
                bool(re.search(r'[2357]+[a-z]+', texte_lower))
    contient_mot_darija_latin = any(mot in texte_lower for mot in MOTS_DARIJA_LATIN)
    if a_arabizi or contient_mot_darija_latin:
        return "darija"

    # 2. Écriture arabe : on distingue darija (mots dialectaux) de l'arabe standard
    contient_arabe = bool(re.search(r'[\u0600-\u06FF]', texte))
    if contient_arabe:
        contient_mot_darija_arabe = any(mot in texte for mot in MOTS_DARIJA_ARABE)
        return "darija" if contient_mot_darija_arabe else "arabe"

    # 3. Mots-clés anglais/français (fiable même sur des phrases courtes)
    mots = set(re.findall(r"[a-zàâäéèêëïîôöùûüç']+", texte_lower))
    score_en = len(mots & MOTS_ANGLAIS)
    score_fr = len(mots & MOTS_FRANCAIS)
    if score_en > score_fr:
        return "anglais"
    if score_fr > score_en:
        return "francais"

    # 4. En dernier recours seulement, langdetect (peu fiable sur phrases très courtes)
    try:
        code = detect(texte)
        if code == "en":
            return "anglais"
        if code == "fr":
            return "francais"
    except Exception:
        pass

    return "francais"  # langue par défaut si la détection échoue/est incertaine


INSTRUCTIONS_LANGUE = {
    "francais": "Réponds en français.",
    "anglais": "Réponds en anglais (English). Translate naturally, do not mix in French words.",
    "arabe": "أجب باللغة العربية الفصحى (Modern Standard Arabic). لا تخلط مع الفرنسية.",
    "darija": "جاوب بالدارجة المغربية، بطريقة طبيعية ومفهومة كيف ما كيهضرو الناس فالمغرب. ماشي بالعربية الفصحى.",
}

def generer_reponse_llm(question, contexte, niveau="generaliste", langue="francais"):
    niveau = niveau.lower().strip()
    if niveau not in CONSIGNES_NIVEAU:
        niveau = "generaliste"

    if langue not in INSTRUCTIONS_LANGUE:
        langue = "francais"

    consigne_niveau = CONSIGNES_NIVEAU[niveau]
    consigne_langue = INSTRUCTIONS_LANGUE[langue]

    prompt = f"""Tu es BlaDino, l'assistant virtuel expert du patrimoine marocain pour la plateforme KenzBladi.
Réponds de manière polie et professionnelle.
Utilise les informations du CONTEXTE ci-dessous pour répondre à la question de l'utilisateur (le contexte est en français, mais tu dois traduire/reformuler ta réponse dans la langue demandée).
Si le contexte ne contient pas l'information demandée, dis poliment, dans la langue demandée, que tu n'as pas cette information dans le catalogue actuel, sans inventer de réponse.
Ne mentionne pas le mot "contexte" dans ta réponse, parle naturellement.

LANGUE DE RÉPONSE OBLIGATOIRE : {consigne_langue}

NIVEAU DE RÉPONSE ATTENDU : {niveau.upper()}
{consigne_niveau}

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
        niveau = (donnees.niveau or "generaliste").lower().strip()
        if niveau not in CONSIGNES_NIVEAU:
            niveau = "generaliste"

        # Détection automatique de la langue de la question (pas besoin que l'utilisateur la précise)
        langue = detecter_langue(question_utilisateur)

        # Un niveau expert/spécialiste bénéficie de plus de contexte qu'un niveau généraliste
        k_par_niveau = {"generaliste": 2, "specialiste": 3, "expert": 5}
        k = k_par_niveau[niveau]

        resultats = db.similarity_search(question_utilisateur, k=k)

        if len(resultats) > 0:
            contexte = "\n\n".join([doc.page_content for doc in resultats])
        else:
            contexte = "Aucune information trouvée dans le catalogue."

        reponse_ia = generer_reponse_llm(question_utilisateur, contexte, niveau, langue)

        return {"reponse": reponse_ia, "niveau": niveau, "langue": langue}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def index():
    return {"status": "En ligne", "application": "BlaDino Chatbot Server"}