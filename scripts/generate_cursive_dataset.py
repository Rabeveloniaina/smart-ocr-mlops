"""
Génère un dataset de mots et courtes expressions en écriture manuscrite/cursive
(polices script Windows + déformations papier/encre) pour améliorer le CRNN sur
les documents manuscrits en minuscules/mixte.

Sortie :
  data/cursive_train/images/*.png + labels.json
  data/cursive_val/images/*.png + labels.json

Le charset reste celui de params.yaml (71 caractères, sans accents), les textes
sont donc normalisés (accents retirés). Longueur max 16 caractères (T=32 du CRNN).
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

# Polices manuscrites / cursives Windows (ordre : les plus proches d'une écriture naturelle)
SCRIPT_FONTS = [
    "Inkfree.ttf", "segoepr.ttf", "segoeprb.ttf", "BRADHITC.TTF",
    "segoesc.ttf", "segoescb.ttf", "LHANDW.TTF", "CALIST.TTF", "CALISTB.TTF",
    "FREESCPT.TTF", "ITCEDSCR.TTF", "BRUSHSCI.TTF", "MISTRAL.TTF",
    "SCRIPTBL.TTF", "FRSCRIPT.TTF", "VIVALDII.TTF", "PAPYRUS.TTF",
    "Gabriola.ttf", "comic.ttf", "comici.ttf",
]
PRINT_FONTS = [
    "arial.ttf", "ariali.ttf", "calibri.ttf", "calibrii.ttf",
    "times.ttf", "timesi.ttf", "segoeui.ttf", "segoeuii.ttf",
]

# Mots français (sans accents) très fréquents + vocabulaire courant / littéraire
MOTS_FR = [
    "le", "la", "les", "un", "une", "des", "de", "du", "au", "aux", "et", "ou",
    "mais", "donc", "or", "ni", "car", "que", "qui", "quoi", "dont", "ou",
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "me", "te",
    "se", "ce", "cet", "cette", "ces", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "notre", "votre", "leur", "leurs", "dans", "sur",
    "sous", "avec", "sans", "pour", "par", "vers", "chez", "entre", "depuis",
    "pendant", "avant", "apres", "encore", "deja", "toujours", "jamais",
    "est", "sont", "etait", "etaient", "sera", "seront", "a", "ont", "avoir",
    "etre", "faire", "fait", "dit", "dire", "voir", "voit", "savoir", "savez",
    "pouvoir", "peut", "vouloir", "veut", "devoir", "doit", "falloir", "faut",
    "aller", "va", "venir", "vient", "prendre", "prend", "donner", "donne",
    "parler", "parle", "penser", "pense", "trouver", "trouve", "aimer", "aime",
    "choisir", "choisis", "tisser", "tisse", "esperer", "espere", "couper",
    "coupera", "passionner", "passionne", "vous", "savez", "chaque", "roman",
    "theme", "autour", "patiemment", "toile", "intrigue", "souffle", "livre",
    "histoire", "page", "mot", "mots", "phrase", "texte", "lettre", "lettres",
    "image", "monde", "temps", "jour", "nuit", "vie", "coeur", "main", "yeux",
    "homme", "femme", "enfant", "ami", "amis", "maison", "ville", "pays",
    "route", "chemin", "porte", "fenetre", "table", "chaise", "papier",
    "crayon", "stylo", "encre", "ligne", "lignes", "parole", "voix", "silence",
    "bonjour", "bonsoir", "merci", "oui", "non", "peut", "tres", "bien",
    "beau", "belle", "grand", "grande", "petit", "petite", "nouveau", "nouvelle",
    "premier", "premiere", "dernier", "derniere", "meme", "autre", "autres",
    "tout", "tous", "toute", "toutes", "rien", "chose", "choses", "gens",
    "ici", "la", "loin", "pres", "vite", "lentement", "doucement", "ensemble",
    "smart", "ocr", "hello", "world", "test", "code", "data", "model",
]
PHRASES_FR = [
    "bonjour", "bonsoir", "merci", "oui non", "tres bien", "un roman",
    "le theme", "la toile", "une histoire", "mon livre", "votre texte",
    "smart ocr", "hello world", "il etait une fois", "je vous remercie",
    "vous savez", "chaque roman", "qui me passionne", "je choisis",
    "je tisse", "le souffle", "d'une intrigue", "l'espoir", "bonne lecture",
    "page 12", "texte 2026", "image 1", "total 120", "ref 001",
]


def load_params():
    with open(ROOT / "params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_fonts():
    fonts_dir = Path("C:/Windows/Fonts")
    script, printed = [], []
    for name in SCRIPT_FONTS:
        p = fonts_dir / name
        if p.exists():
            script.append(str(p))
    for name in PRINT_FONTS:
        p = fonts_dir / name
        if p.exists():
            printed.append(str(p))
    if not script:
        # Fallback Linux / autres systèmes
        for p in Path("/usr/share/fonts").rglob("*.ttf"):
            script.append(str(p))
        printed = script
    return script, printed


def make_paper_background(h: int, w: int, rng) -> np.ndarray:
    """Papier clair légèrement froissé (dégradé + plis + grain)."""
    base = rng.randint(232, 250)
    bg = np.full((h, w), base, dtype=np.float32)
    # Dégradé lumineux doux
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    angle = rng.uniform(0, 2 * math.pi)
    grad = (math.cos(angle) * xx + math.sin(angle) * yy) * rng.uniform(2, 9)
    bg += grad
    # Plis de papier (lignes floues plus sombres/claires)
    for _ in range(rng.randint(0, 3)):
        x0, y0 = rng.randint(0, w), rng.randint(0, h)
        x1, y1 = rng.randint(0, w), rng.randint(0, h)
        overlay = np.zeros((h, w), dtype=np.uint8)
        val = 255 if rng.random() < 0.5 else 0
        cv2.line(overlay, (x0, y0), (x1, y1), val, thickness=rng.randint(5, 24))
        overlay = cv2.GaussianBlur(overlay, (31, 31), 0).astype(np.float32) / 255.0
        bg += (overlay - 0.5) * rng.uniform(8, 26)
    noise = np.random.normal(0, rng.uniform(1.5, 5.5), (h, w))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return bg


def _apply_elastic(img: np.ndarray, rng, strength: float = 5.0) -> np.ndarray:
    h, w = img.shape
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (11, 11), 0) * strength
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (11, 11), 0) * strength
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    bg = int(np.median(img))
    return cv2.remap(img, mx + dx, my + dy, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


def render_cursive_text(text: str, font_path: str, target_h: int, target_w: int, rng) -> np.ndarray | None:
    """Rend une ligne de texte manuscrite sur fond papier bruité, en 32x256."""
    H, W = target_h * 4, target_w * 4  # 128 x 1024
    try:
        # Taille de police adaptée à la largeur
        size = rng.randint(int(H * 0.46), int(H * 0.76))
        font = None
        bbox = None
        for _ in range(10):
            font = ImageFont.truetype(font_path, size=size)
            tmp = Image.new("L", (W, H), 0)
            d = ImageDraw.Draw(tmp)
            bbox = d.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if tw <= W * 0.86 and th <= H * 0.86:
                break
            ratio = min(W * 0.84 / max(1, tw), H * 0.84 / max(1, th))
            size = max(12, int(size * ratio * 0.97))
            if size <= 14:
                break
        if font is None or bbox is None:
            return None
        mask_img = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(mask_img)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= 0 or th <= 0 or tw > W * 0.96:
            return None
        x = int((W - tw) / 2 - bbox[0] + rng.randint(-14, 14))
        y = int((H - th) / 2 - bbox[1] + rng.randint(-10, 10))
        draw.text((x, y), text, fill=255, font=font)
        ink_mask = np.array(mask_img, dtype=np.float32) / 255.0

        # Légère rotation / inclinaison
        if rng.random() < 0.8:
            angle = rng.uniform(-4.5, 4.5)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
            ink_mask = cv2.warpAffine(ink_mask, M, (W, H), flags=cv2.INTER_LINEAR)
        if rng.random() < 0.25:
            ink_mask = _apply_elastic((ink_mask * 255).astype(np.uint8), rng, rng.uniform(2, 6)).astype(np.float32) / 255.0

        # Épaisseur du trait (stylo fin / feutre)
        k = rng.randint(1, 3)
        if rng.random() < 0.35:
            ksz = np.ones((k, k), np.uint8)
            ink_u8 = (ink_mask * 255).astype(np.uint8)
            ink_u8 = cv2.dilate(ink_u8, ksz, iterations=1) if rng.random() < 0.5 else \
                cv2.erode(ink_u8, ksz, iterations=1)
            ink_mask = ink_u8.astype(np.float32) / 255.0
        if rng.random() < 0.15:
            ink_mask = cv2.GaussianBlur(ink_mask, (3, 3), 0)

        bg = make_paper_background(H, W, rng).astype(np.float32)
        ink_level = rng.uniform(25, 105)
        out = bg * (1.0 - ink_mask) + ink_level * ink_mask
        out = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_AREA)
    except Exception:
        return None


def sample_text(rng, allowed: set) -> str:
    r = rng.random()
    if r < 0.42:
        text = rng.choice(MOTS_FR)
    elif r < 0.66:
        a = rng.choice(MOTS_FR)
        b = rng.choice(MOTS_FR)
        text = f"{a} {b}"
        if len(text) > 16:
            text = a
    elif r < 0.80:
        text = rng.choice(PHRASES_FR)
        if len(text) > 16 and rng.random() < 0.7:
            text = rng.choice(MOTS_FR)
    elif r < 0.92:
        length = rng.randint(3, 10)
        chars = [rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length)]
        text = "".join(chars)
    else:
        a = rng.choice(MOTS_FR)
        n = rng.randint(1, 3)
        text = a + " " + "".join(rng.choice("0123456789") for _ in range(n))
    # Casse : minuscules majoritaires (écriture manuscrite), parfois Capitale ou MAJ
    mode = rng.random()
    if mode < 0.55:
        text = text.lower()
    elif mode < 0.80:
        text = text[:1].upper() + text[1:]
    elif mode < 0.92:
        text = text.upper()
    # sinon mixte tel quel
    text = "".join(c for c in text if c in allowed)
    text = " ".join(text.split())
    return text


def generate_split(out_dir: Path, num_samples: int, seed: int, params: dict,
                   script_fonts: list, print_fonts: list):
    charset = params["data"]["charset"]
    allowed = set(charset)
    target_h = params["data"]["image_height"]
    target_w = params["data"]["image_width"]
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np.random.seed(seed)
    if not script_fonts and not print_fonts:
        raise RuntimeError("Aucune police disponible")

    labels = {}
    i = 0
    attempted = 0
    pbar = tqdm(total=num_samples, desc=f"Génération cursive -> {out_dir.name}")
    while len(labels) < num_samples:
        attempted += 1
        if attempted > num_samples * 30:
            raise RuntimeError("Impossible de générer assez d'échantillons")
        text = sample_text(rng, allowed)
        if not text or len(text) > 16:
            continue
        # 88% police script/manuscrite, 12% police imprimée (évite l'oubli du style imprimé)
        use_print = print_fonts and rng.random() < 0.12
        fp = rng.choice(print_fonts if use_print else script_fonts)
        img = render_cursive_text(text, fp, target_h, target_w, rng)
        if img is None:
            continue
        fname = f"cur_{i:05d}.png"
        cv2.imwrite(str(images_dir / fname), img)
        labels[fname] = text
        i += 1
        pbar.update(1)
    pbar.close()
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"{out_dir}: {len(labels)} images générées")
    print("Exemples :", list(labels.values())[:10])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--val-samples", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    params = load_params()
    script_fonts, print_fonts = get_fonts()
    print(f"{len(script_fonts)} polices script, {len(print_fonts)} polices imprimées")
    generate_split(ROOT / "data" / "cursive_train", args.train_samples, args.seed,
                   params, script_fonts, print_fonts)
    generate_split(ROOT / "data" / "cursive_val", args.val_samples, args.seed + 1,
                   params, script_fonts, print_fonts)


if __name__ == "__main__":
    main()
