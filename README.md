# ML Service – Reconnaissance faciale pour IDNat

Service Flask de reconnaissance faciale utilisant DeepFace.  
Expose des endpoints :

- `/extract` : extrait l’embedding d’une image (base64)
- `/search` : recherche par similarité dans une base vectorielle
- `/add` : ajoute un embedding à la base
- `/remove` : supprime un embedding

## Installation

```bash
python -m venv venv
source venv/bin/activate  # ou venv\Scripts\activate
pip install -r requirements.txt
python app.py