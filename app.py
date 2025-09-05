from waitress import serve
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

# Initialiser l'application Flask
app = Flask(__name__)

# Charger le modèle une seule fois
model = SentenceTransformer("all-MiniLM-L6-v2")

@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()

    # Extraire correctement les tickets depuis le champ body
    new_ticket_list = data.get("new_ticket", {}).get("body", [])
    existing_tickets_list = []
    for item in data.get("existing_tickets", []):
        existing_tickets_list.extend(item.get("body", []))

    if not new_ticket_list:
        return jsonify({"error": "new_ticket.body est vide"}), 400
    if not existing_tickets_list:
        return jsonify({"error": "existing_tickets.body est vide"}), 400

    # On prend le premier ticket comme nouveau ticket
    new_ticket = new_ticket_list[0]

    print("📥 new_ticket =", new_ticket)
    print("📥 existing_tickets =", existing_tickets_list)  # <-- debug

    # Vérifier que chaque ticket a bien les clés attendues
    texts = []
    for t in existing_tickets_list:
        summary = t.get("summary", "")
        description = t.get("description", "")
        texts.append(summary + " " + description)

    # Encoder en vecteurs avec le modèle
    vectors = model.encode(texts, convert_to_numpy=True)

    # Créer l'index FAISS
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # Encoder le nouveau ticket
    query_text = new_ticket['summary'] + " " + new_ticket['description']
    query_vec = model.encode([query_text], convert_to_numpy=True)

    # Rechercher les K tickets les plus proches
    k = min(5, len(existing_tickets_list))
    distances, indices = index.search(query_vec, k)

    print("Distances:", distances)  # Debug

    # Filtrer les résultats par seuil
    threshold = 1.0
    results = []
    for distance, i in zip(distances[0], indices[0]):
        if distance < threshold:
            results.append(existing_tickets_list[i])

    # Retourner les résultats
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
