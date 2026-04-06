import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from face_utils import base64_to_image, extract_embedding
from vector_store import vector_store
import logging

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)

@app.route('/extract', methods=['POST'])
def extract():
    """
    Endpoint pour extraire l'embedding d'une image.
    Reçoit : { "imageBase64": "data:image/jpeg;base64,..." }
    Retourne : { "embedding": [0.1, 0.2, ...] }
    """
    data = request.get_json()
    if not data or 'imageBase64' not in data:
        return jsonify({"error": "Missing imageBase64"}), 400

    try:
        image_rgb = base64_to_image(data['imageBase64'])
        embedding = extract_embedding(image_rgb)
        return jsonify({"embedding": embedding})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logging.exception("Erreur lors de l'extraction")
        return jsonify({"error": "Internal server error"}), 500

@app.route('/search', methods=['POST'])
def search():
    """
    Endpoint pour rechercher des visages similaires à partir d'un embedding.
    Reçoit : { "embedding": [...], "threshold": 0.5, "maxResults": 10 }
    Retourne : [ { "citizenId": "1", "score": 0.95 }, ... ]
    """
    data = request.get_json()
    if not data or 'embedding' not in data:
        return jsonify({"error": "Missing embedding"}), 400

    query_embedding = data['embedding']
    threshold = data.get('threshold', 0.5)
    max_results = data.get('maxResults', 10)

    try:
        results = vector_store.search(query_embedding, threshold, max_results)
        return jsonify(results)
    except Exception as e:
        logging.exception("Erreur lors de la recherche")
        return jsonify({"error": "Internal server error"}), 500

@app.route('/add', methods=['POST'])
def add():
    """
    Endpoint pour ajouter un embedding (appelé par le backend après création d'un citoyen).
    Reçoit : { "citizenId": "123", "embedding": [...] }
    """
    data = request.get_json()
    if not data or 'citizenId' not in data or 'embedding' not in data:
        return jsonify({"error": "Missing citizenId or embedding"}), 400

    citizen_id = data['citizenId']
    embedding = data['embedding']
    vector_store.add_embedding(citizen_id, embedding)
    return jsonify({"status": "ok"})

@app.route('/remove', methods=['POST'])
def remove():
    """
    Endpoint pour supprimer un embedding (optionnel).
    Reçoit : { "citizenId": "123" }
    """
    data = request.get_json()
    if not data or 'citizenId' not in data:
        return jsonify({"error": "Missing citizenId"}), 400

    citizen_id = data['citizenId']
    vector_store.remove_embedding(citizen_id)
    return jsonify({"status": "ok"})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "UP"}), 200

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)