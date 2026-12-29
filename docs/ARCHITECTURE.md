# Smart OCR MLOps — Architecture complète

![Architecture complète du pipeline](architecture_pipeline.png)

> Schéma haute résolution : `docs/architecture_pipeline.png` (source HTML : `docs/architecture_pipeline.html`)

## Liens

- **Repository (code de l'IA + endpoint API)** : https://github.com/Rabeveloniaina/smart-ocr-mlops
- **Déploiement final (Hugging Face Spaces, Gradio)** : https://huggingface.co/spaces/rabeveloniaina/smart-ocr-mlops

## Pipeline de bout en bout

```mermaid
flowchart LR
    subgraph DATA["1. Données & Versioning (DVC)"]
        A1[Dataset alphanumérique 10k<br/>MNIST + EMNIST Letters + polices Windows/OpenCV] --> A2[preprocessing.py<br/>CLAHE, débruitage, 32x256]
        A2 --> A3[split_dataset.py<br/>Train 80% / Val 10% / Test 10%]
        A4[params.yaml · dvc.yaml · cache DVC]
    end

    subgraph TRAIN["2. Entraînement (PyTorch + MLflow)"]
        B1[CRNN alphanumérique<br/>ResNet18 → 2xBiLSTM → CTC Loss (72 classes)] --> B2[train_alphanumeric.py<br/>head cache → finetune → finalize]
        B2 --> B3[MLflow<br/>params, métriques, artefacts]
    end

    subgraph EVAL["3. Évaluation & Artefacts"]
        C1[evaluate.py<br/>CER 32.3% · WER 74.7% · Acc 25.7%] --> C2[models/best_model.pt<br/>model_metadata.json · metrics.json]
    end

    subgraph SERVE["4. Serving & Endpoint API"]
        D1[FastAPI api/main.py<br/>POST /predict · GET /health · GET /model-info · UI /]
        D2[OCRPredictor<br/>CRNN PyTorch + fallback EasyOCR]
        D3[Dockerfile · docker-compose.yml · render.yaml]
        D1 --> D2
    end

    subgraph DEPLOY["5. Déploiement & CI/CD"]
        E1[GitHub Actions<br/>ci.yml · cd.yml · train.yml]
        E2[Hugging Face Spaces<br/>app.py Gradio — déploiement final]
        E3[Streamlit Cloud<br/>streamlit_app.py]
    end

    subgraph MON["6. Monitoring & Drift (Evidently AI)"]
        F1[metrics_store.py<br/>production_inferences.jsonl] --> F2[evidently_report.py<br/>rapports HTML/JSON]
        F2 --> F3[alerts.py<br/>seuil de drift]
    end

    subgraph RETRAIN["7. Rétraining Automatique"]
        G1[src/retraining.py<br/>Challenger vs Champion] --> G2{Promotion<br/>gain CER >= 2% ?}
        G2 -- Oui --> G3[Mise à jour best_model.pt<br/>+ model_metadata.json]
        G2 -- Non --> G4[Modèle champion conservé]
    end

    DATA --> TRAIN --> EVAL --> SERVE --> DEPLOY --> MON --> RETRAIN
    G3 -. boucle de rétraining .-> TRAIN
```

## Rôles des composants

| Étape | Composant | Fichiers clés | Rôle |
|---|---|---|---|
| 1 | Données & DVC | `scripts/`, `src/preprocessing.py`, `dvc.yaml`, `params.yaml` | Génération/téléchargement, prétraitement (CLAHE, 32×256), split 80/10/10, versioning |
| 2 | Entraînement | `src/train.py`, `src/models/crnn.py`, `src/data/` | CRNN ResNet18 + 2×BiLSTM + CTC, augmentation, MLflow |
| 3 | Évaluation | `src/evaluate.py`, `src/models/ctc_decoder.py`, `models/` | CER/WER/Accuracy, greedy & beam search, artefacts |
| 4 | Serving | `api/main.py`, `api/model_loader.py`, `src/predict.py`, `Dockerfile`, `docker-compose.yml` | Endpoint REST FastAPI, UI web, deux moteurs OCR, conteneurisation |
| 5 | Déploiement / CI-CD | `.github/workflows/`, `app.py`, `streamlit_app.py`, `render.yaml` | Tests, build/push GHCR, ré-entraînement manuel, Gradio (Hugging Face Spaces), Streamlit |
| 6 | Monitoring | `monitoring/metrics_store.py`, `monitoring/evidently_report.py`, `monitoring/alerts.py` | Journalisation des inférences, rapports de drift HTML/JSON, alertes |
| 7 | Rétraining | `src/retraining.py` | Comparaison challenger/champion (gain CER ≥ 2%) et promotion |

## Performances actuelles

- **Dataset** : 10 000 images alphanumériques (8 000 train / 1 000 val / 1 000 test, 71 caractères)
- **CER (test)** : 32.26 %
- **WER (test)** : 74.68 %
- **Accuracy (test)** : 25.70 %
- **Confiance moyenne** : 92.83 %
- **Modèle** : CRNN alphanumérique — ResNet18 + 2×BiLSTM (256) + CTC Loss (72 classes)
- **Entraînement** : 3 phases (`head` CNN gelé → `finetune` end-to-end → `finalize`)
