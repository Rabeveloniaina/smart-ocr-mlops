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
short_description: "OCR alphanumérique : CRNN PyTorch + EasyOCR"
---

# Smart OCR MLOps — Démonstration Hugging Face Spaces

Application **Gradio** de reconnaissance de texte manuscrit et imprimé.

- **Modèle sur-mesure** : CRNN alphanumérique (ResNet18 + 2×BiLSTM + CTC Loss, 71 caractères / 72 classes)
- **Dataset** : 10 000 images (8 000 train / 1 000 val / 1 000 test) — MNIST, EMNIST Letters et polices système
- **Moteur de secours** : EasyOCR (texte libre complexe)
- **Décodage** : CTC Greedy ou Beam Search
- **Métriques (test, 1 000 images)** : CER 32.26 % · WER 74.68 % · Accuracy 25.70 % · Confiance moyenne 92.83 %
- **Repository complet (code IA, API FastAPI, DVC, MLflow, Docker, CI/CD)** :
  https://github.com/Rabeveloniaina/smart-ocr-mlops

## Utilisation

1. Téléversez une image de document manuscrit ou imprimé.
2. Choisissez le moteur : **CRNN PyTorch (Sur-mesure)** ou **EasyOCR**.
3. Activez éventuellement **Beam Search**.
4. Cliquez sur **⚡ Transcrire le texte**.

## Endpoint API

L'API REST FastAPI (`POST /predict`, `GET /health`, `GET /model-info`) est disponible dans le repository GitHub, dans le dossier `api/`.
