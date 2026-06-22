import json
import os
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def charger_donnees_kenzbladi():
    documents = []
    # Chemin relatif au script (au lieu d'un chemin codé en dur sur un PC spécifique),
    # pour que le script fonctionne quel que soit l'endroit où le projet est cloné.
    chemin_fichier = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "taxonomie_clean.json")
    
    with open(chemin_fichier, "r", encoding="utf-8") as f:
        taxonomies = json.load(f)
        for item in taxonomies:
            # Récupération des données textuelles
            translations = item.get("translations", [{}])
            designation = translations[0].get("designation", "Inconnu")
            description = translations[0].get("description", "")
            raw_carac = item.get("metadata", {}).get("caracteristiquesRaw", "")
            
            # Construction du bloc de texte pour l'IA
            contenu_texte = f"Produit/Patrimoine : {designation}. Description : {description}. Caractéristiques : {raw_carac}"
            
            doc = Document(
                page_content=contenu_texte,
                metadata={"source": "taxonomie", "code": item.get("code")}
            )
            documents.append(doc)
            
    print(f"✅ {len(documents)} documents chargés en mémoire.")
    return documents

def creer_base_vectorielle(documents):
    print("⏳ Initialisation du modèle d'IA (Embedding)... Merci de patienter...")
    
    # Modèle multilingue (FR/EN/AR, et raisonnablement robuste sur l'arabe dialectal écrit en arabe)
    # au lieu du modèle anglophone all-MiniLM-L6-v2, pour que la recherche fonctionne
    # peu importe la langue de la question (français, anglais, arabe, darija).
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    print("⏳ Création de la base de données vectorielle Chroma... (Cela peut prendre 1 à 2 minutes la première fois)")
    
    # Création de la base de données dans un dossier nommé "chroma_db"
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("✅ Base de données vectorielle créée avec succès et enregistrée dans './chroma_db' !")
    return vector_store

if __name__ == "__main__":
    # 1. Charger les textes
    docs = charger_donnees_kenzbladi()
    
    # 2. Les transformer en vecteurs
    db = creer_base_vectorielle(docs)
    
    # 3. TEST : On simule une recherche de l'utilisateur
    requete = "Je cherche de l'huile de pépins de figue de barbarie"
    print(f"\n🔍 Test de recherche pour : '{requete}'")
    
    resultats = db.similarity_search(requete, k=2) # On demande les 2 meilleurs résultats
    
    print("\n🤖 Résultats trouvés par l'IA :")
    for i, res in enumerate(resultats):
        print(f"\n--- Résultat {i+1} ---")
        print(res.page_content)