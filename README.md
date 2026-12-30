# Smart OCR MLOps Pipeline

Pipeline de reconnaissance de texte manuscrit et déploiement MLOps.

---

## Architecture

![Architecture complète du pipeline MLOps](docs/architecture_pipeline.png)

> Schéma détaillé et description complète : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

Le projet implémente un cycle de vie MLOps complet :

```
[DVC Data] -> [Preprocessing & Training (CRNN)] -> [MLflow Tracking] -> [FastAPI Server] -> [Docker]
     ^                                                                        |
     |                                                                        v
     +------------------- [Retraining (Evidently AI Drift)] <-----------------+
```

- **Repository** : https://github.com/Rabeveloniaina/smart-ocr-mlops
- **Déploiement final (Hugging Face Spaces)** : https://huggingface.co/spaces/rabeveloniaina/smart-ocr-mlops

### Composants techniques

- **Modèle** : CRNN alphanumérique + mots manuscrits/cursifs (ResNet18 backbone + BiLSTM + CTC Loss) — lettres, chiffres et ponctuation
- **Dataset** : alphanumérique (MNIST, EMNIST Letters, polices système) + **mots manuscrits/cursifs** (polices script, papier froissé/bruit) ; fine-tuning sur 9 000 images (5 000 alnum + 4 000 cursif), val 800, test 1 000 + test cursif 300
- **Métriques (test)** : CER **26.34 %** · WER 63.37 % · Accuracy 35.50 % (confiance 93.8 %) ; **test cursif** : CER 29.60 % · WER 60.00 % · Accuracy 32.67 %
- **Limite CRNN** : lignes courtes imprimées/majuscules et mots manuscrits simples ; pour un paragraphe manuscrit cursif multi-lignes, utiliser **EasyOCR** (l'UI affiche un avertissement explicite). L'inférence redresse le texte incliné (deskew), segmente les lignes et les mots, et le CRNN reconnaît désormais plusieurs mots sur un paragraphe manuscrit (testé sur une image réelle : 8 lignes détectées, mots lisibles `Vous savez`, `je choisis`, `je tisse patiemment`, `coupera`, `souffle`).
- **Data Versioning** : DVC (`dvc.yaml`, `params.yaml`)
- **Tracking des expériences** : MLflow
- **Serving** : FastAPI REST API (`/predict`, `/health`, `/model-info`)
- **Monitoring** : Evidently AI (Data Drift, Confidence Drift, Latency)
- **Conteneurisation** : Docker & Docker Compose
- **CI/CD** : GitHub Actions

---

## Structure du projet

```text
smart-ocr-mlops/
├── .github/workflows/ci.yml
├── api/
│   ├── main.py
│   ├── model_loader.py
│   ├── schemas.py
│   └── templates/index.html
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── models/
│   ├── best_model.pt
│   ├── model_metadata.json
│   └── evaluation_metrics.json
├── monitoring/
│   ├── alerts.py
│   ├── evidently_report.py
│   └── metrics_store.py
├── scripts/
│   ├── download_real_dataset.py
│   ├── train_alphanumeric.py
│   └── split_dataset.py
├── assets/
│   └── examples/
├── src/
│   ├── data/
│   │   ├── augmentation.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── crnn.py
│   │   └── ctc_decoder.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── retraining.py
├── tests/
│   ├── test_api.py
│   ├── test_model.py
│   └── test_preprocessing.py
├── docker-compose.yml
├── Dockerfile
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

---

## Installation et exécution

### 1. Environnement virtuel

```bash
python -m venv .venv
# Sur Windows :
.venv\Scripts\activate
# Sur Linux/macOS :
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Exécution du pipeline complet

```bash
python demo.py
```

Ou étape par étape avec DVC :

```bash
dvc repro
```

### 3. Lancement de l'API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- Interface Web : [http://localhost:8000/](http://localhost:8000/)
- Documentation Swagger : [http://localhost:8000/docs](http://localhost:8000/docs)
- Le moteur **CRNN** est utilisé par défaut ; pour EasyOCR : `POST /predict?engine=easyocr` (ou `engine=crnn` explicitement).

### 4. Tests unitaires

```bash
pytest
```

### 5. Déploiement Docker

```bash
docker-compose up --build -d
```

### 6. Déploiement Hugging Face Spaces (Gradio)

Le dossier prêt à déployer se trouve dans [`hf-space/`](hf-space/). Guide complet : [`docs/DEPLOY_HUGGINGFACE.md`](docs/DEPLOY_HUGGINGFACE.md).

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\hf.exe repos create rabeveloniaina/smart-ocr-mlops --type space --sdk gradio --flavor zero-a10g --public --exist-ok
.\.venv\Scripts\hf.exe upload rabeveloniaina/smart-ocr-mlops .\hf-space . --repo-type space
```

> Sur un compte gratuit, la création d'un Space Gradio sur `cpu-basic` renvoie `402 Payment Required` (PRO requis) ; le flavor `zero-a10g` (ZeroGPU) fonctionne sans PRO.

Application en ligne : https://huggingface.co/spaces/rabeveloniaina/smart-ocr-mlops
