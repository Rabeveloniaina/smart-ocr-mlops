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

- **Modèle sur-mesure** : CRNN alphanumérique + mots manuscrits/cursifs (ResNet18 + 2×BiLSTM + CTC Loss, 71 caractères / 72 classes)
- **Dataset** : alphanumérique (MNIST, EMNIST Letters, polices système) + 4 600 images de mots manuscrits/cursifs ; fine-tuning 9 000 train / 800 val
- **Moteur de secours** : EasyOCR (texte libre complexe)
- **Décodage** : CTC Greedy ou Beam Search + redressement (deskew) + segmentation lignes/mots
- **Métriques (test alnum, 1 000 images)** : CER 26.34 % · WER 63.37 % · Accuracy 35.50 % · Confiance moyenne 93.81 %
- **Test cursif (300 images)** : CER 29.60 % · WER 60.00 % · Accuracy 32.67 %
- **⚠️ Limite CRNN** : texte court imprimé/majuscules — utilisez **EasyOCR** pour les manuscrits cursifs. Le CRNN est entraîné sur un dataset synthétique court (sans accents, glyphes EMNIST majuscules) ; la cursive liée réelle reste hors distribution (le CER est mesuré sur le test synthétique). L'interface affiche cet avertissement.
- **Repository complet (code IA, API FastAPI, DVC, MLflow, Docker, CI/CD)** :
  https://github.com/Rabeveloniaina/smart-ocr-mlops

## Utilisation

1. Téléversez une image de document manuscrit ou imprimé.
2. Choisissez le moteur : **CRNN PyTorch (Sur-mesure)** ou **EasyOCR**.
3. Activez éventuellement **Beam Search**.
4. Cliquez sur **⚡ Transcrire le texte**.

## Endpoint API

L'API REST FastAPI (`POST /predict`, `GET /health`, `GET /model-info`) est disponible dans le repository GitHub, dans le dossier `api/`.
