# Déploiement sur Hugging Face Spaces

Le dossier [`hf-space/`](../hf-space/) contient tout ce qu'il faut pour déployer l'application Gradio (`app.py`) sur Hugging Face Spaces :

```text
hf-space/
├── README.md              # Configuration du Space (frontmatter YAML : sdk: gradio)
├── app.py                 # Application Gradio (CRNN PyTorch + EasyOCR)
├── requirements.txt       # Dépendances allégées (CPU)
├── .gitattributes         # Suivi Git LFS pour best_model.pt (~53 Mo, poids d'inférence seuls)
├── params.yaml            # Hyperparamètres + charset
├── models/
│   ├── best_model.pt
│   ├── model_metadata.json
│   ├── metrics.json
│   └── evaluation_metrics.json
└── src/
    ├── predict.py
    ├── preprocessing.py
    └── models/
        ├── crnn.py
        └── ctc_decoder.py
```

> Le dossier `hf-space/` est autonome : seuls les fichiers nécessaires à l'inférence sont inclus.
>
> Le modèle `models/best_model.pt` (~53 Mo) est copié depuis la racine du dépôt (`models/best_model.pt`) et ignoré par Git dans `hf-space/`. Après un clone, le copier avant l'upload :
> ```powershell
> Copy-Item models\best_model.pt hf-space\models\best_model.pt
> ```

---

## Prérequis

1. Un compte Hugging Face : https://huggingface.co/join
2. Un **token d'accès avec droit d'écriture** : https://huggingface.co/settings/tokens
   → *Create new token* → type **Write** → copier le token (`hf_...`)

---

## Méthode 1 — Ligne de commande (recommandée)

Ouvrir un terminal **dans le dossier `smart-ocr-mlops/`** :

```powershell
# 1. Se connecter à Hugging Face (coller le token quand demandé)
.\.venv\Scripts\hf.exe auth login

# 2. Créer le Space (SDK Gradio, CPU basic gratuit, public)
.\.venv\Scripts\hf.exe repo create Rabeveloniaina/smart-ocr-mlops --repo-type space --space-sdk gradio --public

# 3. Envoyer tous les fichiers du dossier hf-space/ vers le Space
.\.venv\Scripts\hf.exe upload Rabeveloniaina/smart-ocr-mlops .\hf-space . --repo-type space
```

Alternative en une seule commande (crée le Space s'il n'existe pas) :

```powershell
.\.venv\Scripts\hf.exe upload Rabeveloniaina/smart-ocr-mlops .\hf-space . --repo-type space
```

Le Space se construit automatiquement (installation des dépendances + chargement du modèle). Suivre l'avancement dans l'onglet **Logs** du Space.

**URL finale** : https://huggingface.co/spaces/Rabeveloniaina/smart-ocr-mlops

> Si le Space existe déjà : l'étape 2 est inutile, l'étape 3 met à jour les fichiers.

---

## Méthode 2 — Interface web Hugging Face

1. Aller sur https://huggingface.co/new-space
2. Renseigner :
   - **Space name** : `smart-ocr-mlops`
   - **License** : MIT
   - **Select the Space SDK** : **Gradio**
   - **Space hardware** : **CPU basic · Free**
   - **Visibility** : Public
3. Cliquer sur **Create Space**.
4. Onglet **Files** → **Add file** → **Upload files** :
   - Téléverser tout le contenu du dossier `hf-space/` en respectant l'arborescence
     (`README.md`, `app.py`, `requirements.txt`, `params.yaml`, `models/...`, `src/...`).
5. Le Space redémarre et l'application est en ligne.

---

## Méthode 3 — Git / Git LFS

```powershell
# Installer Git LFS si nécessaire : https://git-lfs.com
git lfs install

# Cloner le Space (créé vide depuis l'interface web)
git clone https://huggingface.co/spaces/Rabeveloniaina/smart-ocr-mlops
cd smart-ocr-mlops

# Copier le contenu du dossier hf-space/
Copy-Item -Recurse -Force ..\smart-ocr-mlops\hf-space\* .

git add .
git commit -m "feat: deploy Smart OCR Gradio app"
git push
```

---

## Vérification

- Page du Space : `https://huggingface.co/spaces/Rabeveloniaina/smart-ocr-mlops`
- Application en ligne : `https://rabeveloniaina-smart-ocr-mlops.hf.space`
- Tester : téléverser une image → choisir **CRNN PyTorch (Sur-mesure)** → **⚡ Transcrire le texte**.

## Dépannage

| Problème | Solution |
|---|---|
| Build bloqué / dépendances trop lourdes | Vérifier que `requirements.txt` du Space est bien celui de `hf-space/` (version CPU de PyTorch, sans MLflow/DVC/Streamlit) |
| `best_model.pt` manquant ou vide | Utiliser `hf upload` (gère Git LFS automatiquement) ou vérifier `.gitattributes` |
| Premier démarrage lent | Normal : EasyOCR télécharge ses poids au premier lancement ; le CRNN se charge en quelques secondes |
| Erreur de port | `app.py` lit `PORT` (défaut `7860`), port attendu par Hugging Face Spaces |
| Modifier les fichiers plus tard | Relancer `hf upload ...` ou pousser un commit Git |
