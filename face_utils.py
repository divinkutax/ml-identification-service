import cv2
import numpy as np
import base64
from deepface import DeepFace

def base64_to_image(base64_str):
    """
    Convertit une chaîne base64 en image RGB (numpy array).
    Supprime l'en-tête éventuel (ex: "data:image/jpeg;base64,").
    """
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    img_bytes = base64.b64decode(base64_str)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    # Convertir BGR (OpenCV) en RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb

def extract_embedding(image_rgb):
    """
    Extrait l'embedding (encodage) du premier visage détecté dans l'image.
    Utilise le modèle Facenet de deepface (512 dimensions).
    Retourne une liste de floats.
    Lève ValueError si aucun visage n'est trouvé.
    """
    # DeepFace.represent retourne une liste d'encodages pour chaque visage
    # On utilise enforce_detection=True pour lever une erreur si aucun visage
    representations = DeepFace.represent(img_path=image_rgb, model_name='Facenet', enforce_detection=True)
    if not representations:
        raise ValueError("Aucun visage détecté dans l'image")
    # Prendre le premier visage
    embedding = representations[0]['embedding']
    return embedding