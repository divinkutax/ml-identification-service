import numpy as np
from scipy.spatial.distance import cosine

class VectorStore:
    def __init__(self):
        # Dictionnaire : citizen_id -> embedding (liste de floats)
        self.embeddings = {}

    def add_embedding(self, citizen_id, embedding):
        """Ajoute ou met à jour l'embedding d'un citoyen."""
        self.embeddings[str(citizen_id)] = embedding

    def remove_embedding(self, citizen_id):
        """Supprime l'embedding d'un citoyen."""
        self.embeddings.pop(str(citizen_id), None)

    def search(self, query_embedding, threshold=0.5, max_results=10):
        """
        Recherche les citoyens les plus similaires par distance cosinus.
        Retourne une liste de dict {citizenId, score} triée par score décroissant.
        """
        results = []
        for citizen_id, emb in self.embeddings.items():
            # Calcul de similarité cosinus = 1 - distance cosinus
            similarity = 1 - cosine(query_embedding, emb)
            if similarity >= threshold:
                results.append({"citizenId": citizen_id, "score": float(similarity)})
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:max_results]

# Instance globale (pour simplifier)
vector_store = VectorStore()