"""Déploie le dossier hf-space/ sur le Space Hugging Face Gradio.

Prérequis : session Hugging Face authentifiée (`huggingface-cli login` ou HF_TOKEN).
Usage :
    python scripts/deploy_hf_space.py
"""
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "hf-space"
REPO_ID = "rabeveloniaina/smart-ocr-mlops"


def main():
    api = HfApi()
    info = api.space_info(REPO_ID)
    print(f"Space : {REPO_ID} | hardware={info.runtime.hardware} | stage={info.runtime.stage}")
    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=REPO_ID,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", ".git/*"],
        commit_message="Deploy alphanumeric CRNN (ResNet18 + BiLSTM + CTC)",
    )
    print("Déploiement terminé : https://huggingface.co/spaces/" + REPO_ID)


if __name__ == "__main__":
    main()
