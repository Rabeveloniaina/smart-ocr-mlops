---
title: Smart OCR MLOps
emoji: ✨
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
short_description: "OCR manuscrit/imprimé : CRNN PyTorch + EasyOCR"
---

# Smart OCR MLOps — Démonstration Hugging Face Spaces

Application **Gradio** de reconnaissance de texte manuscrit et imprimé.

- **Modèle sur-mesure** : CRNN (ResNet18 + 2×BiLSTM + CTC Loss)
- **Moteur de secours** : EasyOCR (généraliste)
- **Décodage** : CTC Greedy ou Beam Search
- **Métriques (test)** : CER 16.9 % · WER 42.5 % · Accuracy 57.5 % · Confiance moyenne 92.5 %
- **Repository complet (code IA, API FastAPI, DVC, MLflow, Docker, CI/CD)** :
  https://github.com/Rabeveloniaina/smart-ocr-mlops
- **Space Hugging Face** :
  https://huggingface.co/spaces/rabeveloniaina/smart-ocr-mlops

## Utilisation

1. Téléversez une image de document manuscrit ou imprimé.
2. Choisissez le moteur : **CRNN PyTorch (Sur-mesure)** ou **EasyOCR**.
3. Activez éventuellement **Beam Search**.
4. Cliquez sur **⚡ Transcrire le texte**.

## Endpoint API

L'API REST FastAPI (`POST /predict`, `GET /health`, `GET /model-info`) est disponible dans le repository GitHub, dans le dossier `api/`.
