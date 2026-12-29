"""
Préparation d'un dataset OCR ALPHANUMÉRIQUE (lettres + chiffres + ponctuation) :

1. Caractères manuscrits réels :
   - chiffres MNIST (70 000 scans réels)
   - lettres EMNIST Letters (124 800 scans réels, téléchargés depuis un miroir Hugging Face)
   Les caractères sont assemblés en mots, nombres et codes (comme un texte manuscrit).

2. Textes imprimés / calligraphiques :
   - rendus avec les polices système (PIL) : Arial, Times, Calibri, Comic, Ink Free,
     Segoe Script, Lucida Handwriting, Brush Script, French Script, etc.
   - rendus OpenCV Hershey (style sans-serif simple).

Sortie : data/raw/images/*.png (32x256) + data/raw/labels.json
Le pipeline DVC enchaîne ensuite src/preprocessing.py puis scripts/split_dataset.py.
"""
import argparse
import gzip
import json
import random
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import yaml
from loguru import logger
from tqdm import tqdm

EMNIST_BASE = "https://huggingface.co/datasets/Royc30ne/emnist-letters/resolve/main/"
EMNIST_FILES = [
    "emnist-letters-train-images-idx3-ubyte.gz",
    "emnist-letters-train-labels-idx1-ubyte.gz",
    "emnist-letters-test-images-idx3-ubyte.gz",
    "emnist-letters-test-labels-idx1-ubyte.gz",
]

# ---------------------------------------------------------------------------
# Corpus de textes (français + anglais + nombres + codes)
# ---------------------------------------------------------------------------
MOTS_FR = [
    "Bonjour", "Monde", "Smart", "OCR", "Texte", "Manuscrit", "Machine",
    "Apprentissage", "Intelligence", "Artificielle", "Donnees", "Modele",
    "Reseau", "Neurone", "Entrainement", "Validation", "Production",
    "Deploiement", "Serveur", "Conteneur", "Precision", "Performance",
    "Evaluation", "Traitement", "Image", "Caractere", "Lettre", "Phrase",
    "Document", "Formulaire", "Facture", "Contrat", "Rapport", "Analyse",
    "Resultat", "Calcul", "Methode", "Algorithme", "Fonction", "Variable",
    "Parametre", "Couche", "Paris", "Lyon", "Dakar", "Tunis", "Montreal",
    "Abidjan", "Bruxelles", "Janvier", "Fevrier", "Mars", "Avril", "Juin",
    "Juillet", "Aout", "Septembre", "Octobre", "Novembre", "Decembre",
    "Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche",
    "Ingenieur", "Professeur", "Etudiant", "Directeur", "Manager", "Total",
    "Montant", "Prix", "Quantite", "Reference", "Numero", "Adresse",
    "Telephone", "Email", "Date", "Heure", "Projet", "Merci", "Oui", "Non",
]
MOTS_EN = [
    "Smart", "OCR", "Deep", "Learning", "Neural", "Network", "Dataset",
    "Training", "Testing", "Accuracy", "Model", "Python", "Docker",
    "FastAPI", "MLflow", "Streamlit", "GitHub", "Action", "Workflow",
    "ResNet", "LSTM", "Attention", "CTC", "Decoder", "Encoder", "Batch",
    "Epoch", "Loss", "Optimizer", "Scheduler", "Gradient", "Image", "Label",
    "Prediction", "Inference", "Confidence", "Score", "Token", "Class",
    "Layer", "Feature", "Weight", "Pipeline", "Stage", "Data", "Split",
    "London", "Berlin", "Tokyo", "Sydney", "Hello", "World", "Text", "Word",
    "Sentence", "Character", "Invoice", "Contract", "Report", "Form",
    "Document", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Project",
    "Thank", "You", "Yes", "No", "Test", "Code", "Name", "Page",
]
PHRASES = [
    "Smart OCR", "Bonjour Monde", "Hello World", "Machine Learning",
    "Deep Learning", "Texte Manuscrit", "Total 120", "Date 2026",
    "Ref 00123", "Page 1", "Mon Projet", "Data Science", "Pipeline MLOps",
    "Reseau Neuronal", "Intelligence Artificielle", "Facture 2026",
    "Code AB123", "Numero 42", "Nom: Durand", "Tel: 0612", "L'IA en 2026",
    "OUI! NON?", "Bonjour, Monde!", "Test 123", "OCR 2026",
    "Smart OCR 2026", "Hello, World!", "A-B C", "Score 98", "Prix 250",
    "Date: 29/12/2026", "Client: Martin", "Ville: Paris", "Info 100",
]
NOMBRES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "42", "99", "100",
    "200", "500", "1000", "2024", "2025", "2026", "007", "999", "00123",
    "0612", "3.14", "123", "456", "789", "120", "50", "98", "314", "404",
    "808", "777",
]
CODES_PREFIX = ["REF", "CODE", "ID", "NO", "BD", "AB", "XYZ", "A", "B", "K"]

WIN_FONTS = [
    "arial.ttf", "arialbd.ttf", "ariali.ttf", "times.ttf", "timesbd.ttf",
    "timesi.ttf", "calibri.ttf", "calibrib.ttf", "calibrii.ttf",
    "georgia.ttf", "georgiab.ttf", "georgiai.ttf", "cour.ttf", "courbd.ttf",
    "consola.ttf", "consolab.ttf", "verdana.ttf", "verdanab.ttf",
    "trebuc.ttf", "trebucbd.ttf", "bahnschrift.ttf", "impact.ttf",
    "framd.ttf", "segoeui.ttf", "segoeuib.ttf", "AGENCYR.TTF",
    "ARLRDBD.TTF", "CENTURY.TTF", "GOUDOS.TTF", "GOTHIC.TTF",
    # Polices manuscrites / calligraphiques
    "comic.ttf", "comicbd.ttf", "Inkfree.ttf", "segoesc.ttf", "segoescb.ttf",
    "segoepr.ttf", "segoeprb.ttf", "LHANDW.TTF", "BRADHITC.TTF",
    "BRUSHSCI.TTF", "FRSCRIPT.TTF", "SCRIPTBL.TTF", "Gabriola.ttf",
    "MISTRAL.TTF", "PAPYRUS.TTF", "ITCEDSCR.TTF", "CALIST.TTF",
]
LINUX_FONTS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Chargement MNIST / EMNIST (format IDX)
# ---------------------------------------------------------------------------
def _read_idx(path: Path):
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def ensure_emnist(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in EMNIST_FILES:
        dst = raw_dir / fname[:-3]
        if dst.exists() and dst.stat().st_size > 1000:
            continue
        url = EMNIST_BASE + fname
        tmp_gz = raw_dir / fname
        logger.info(f"Téléchargement {fname} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp_gz, "wb") as fh:
            shutil.copyfileobj(r, fh)
        with gzip.open(tmp_gz, "rb") as src, open(dst, "wb") as fh:
            shutil.copyfileobj(src, fh)


def load_real_character_banks(root: Path):
    """Retourne (mnist_digits, emnist_letters, mnist_labels) avec listes d'indices."""
    mnist_raw = root / "mnist" / "MNIST" / "raw"
    emnist_raw = root / "emnist" / "EMNIST" / "raw"
    ensure_emnist(emnist_raw)

    mnist_imgs = []
    mnist_lbls = []
    for split in ("train", "t10k"):
        imgs = _read_idx(mnist_raw / f"{split}-images-idx3-ubyte")
        lbls = _read_idx(mnist_raw / f"{split}-labels-idx1-ubyte")
        mnist_imgs.append(imgs)
        mnist_lbls.append(lbls)
    mnist_imgs = np.concatenate(mnist_imgs, axis=0)
    mnist_lbls = np.concatenate(mnist_lbls, axis=0)
    digit_idx = {str(d): np.where(mnist_lbls == d)[0] for d in range(10)}

    emnist_imgs = []
    emnist_lbls = []
    for split in ("train", "test"):
        imgs = _read_idx(emnist_raw / f"emnist-letters-{split}-images-idx3-ubyte")
        lbls = _read_idx(emnist_raw / f"emnist-letters-{split}-labels-idx1-ubyte")
        emnist_imgs.append(imgs)
        emnist_lbls.append(lbls)
    emnist_imgs = np.concatenate(emnist_imgs, axis=0)
    emnist_lbls = np.concatenate(emnist_lbls, axis=0)
    letter_idx = {
        chr(ord("A") + i): np.where(emnist_lbls == i + 1)[0] for i in range(26)
    }

    logger.info(
        f"Chargement terminé : {len(mnist_imgs)} chiffres MNIST, "
        f"{len(emnist_imgs)} lettres EMNIST"
    )
    return mnist_imgs, digit_idx, emnist_imgs, letter_idx


# ---------------------------------------------------------------------------
# Rendu manuscrit : assemblage de caractères réels MNIST + EMNIST
# ---------------------------------------------------------------------------
def _crop_ink(glyph: np.ndarray, threshold: int = 200) -> np.ndarray:
    mask = glyph < threshold
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return glyph
    return glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render_handwritten(text: str, banks, target_h: int, target_w: int, rng) -> np.ndarray | None:
    """Assemble des caractères manuscrits réels en une ligne de texte."""
    text = text.upper()
    mnist_imgs, digit_idx, emnist_imgs, letter_idx = banks
    CH, CW = 64, 512  # sur-échantillonnage x2 (puis resize 32x256)
    canvas = np.full((CH, CW), rng.randint(228, 255), dtype=np.uint8)

    # Prépare les glyphes (noir sur blanc) et leurs tailles
    glyphs = []
    for ch in text:
        if ch == " ":
            glyphs.append(("space", None, 0))
            continue
        if ch.isdigit():
            if ch not in digit_idx:
                return None
            src = mnist_imgs[rng.choice(digit_idx[ch])]
            glyph = 255 - src
        elif ch.isalpha():
            letter = ch.upper()
            if letter not in letter_idx:
                return None
            src = emnist_imgs[rng.choice(letter_idx[letter])]
            glyph = 255 - src.T  # EMNIST : images stockées transposées
        else:
            return None  # ponctuation -> rendu police

        glyph = _crop_ink(glyph)
        gh, gw = glyph.shape
        th = rng.randint(int(CH * 0.44), int(CH * 0.74))
        tw = max(5, int(gw * th / gh * rng.uniform(0.85, 1.15)))
        glyph = cv2.resize(glyph, (tw, th), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.65:
            angle = rng.uniform(-7, 7)
            pad = 6
            padded = np.full((th + 2 * pad, tw + 2 * pad), 255, dtype=np.uint8)
            padded[pad:pad + th, pad:pad + tw] = glyph
            M = cv2.getRotationMatrix2D(
                ((tw + 2 * pad) / 2.0, (th + 2 * pad) / 2.0), angle, 1.0
            )
            glyph = cv2.warpAffine(
                padded, M, (tw + 2 * pad, th + 2 * pad),
                flags=cv2.INTER_LINEAR, borderValue=255
            )

        if rng.random() < 0.5:
            glyph = np.clip(
                255 - (255 - glyph.astype(np.float32)) * rng.uniform(0.72, 1.0),
                0, 255
            ).astype(np.uint8)
        glyphs.append(("char", glyph, rng.randint(1, 4)))

    # Espaces : largeur relative à la taille moyenne des glyphes
    char_widths = [g[1].shape[1] for g in glyphs if g[0] == "char"]
    avg_w = float(np.mean(char_widths)) if char_widths else 24.0
    total_w = 0
    for kind, glyph, spacing in glyphs:
        if kind == "space":
            total_w += int(avg_w * rng.uniform(0.55, 0.9))
        else:
            total_w += glyph.shape[1] + spacing

    scale = 1.0
    max_usable_w = CW - 28
    if total_w > max_usable_w:
        scale = max_usable_w / total_w
    if scale < 1.0:
        for i, (kind, glyph, spacing) in enumerate(glyphs):
            if kind == "char":
                nh = max(8, int(glyph.shape[0] * scale))
                nw = max(4, int(glyph.shape[1] * scale))
                glyphs[i] = (kind, cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA), spacing)
                avg_w = max(4.0, avg_w * scale)
        total_w = int(total_w * scale)

    start_x = max(8, int((CW - total_w) / 2 + rng.randint(-12, 12)))
    x = start_x
    baseline_jitter = rng.randint(-4, 4)
    slant = rng.uniform(-0.08, 0.08)
    for kind, glyph, spacing in glyphs:
        if kind == "space":
            x += max(6, int(avg_w * rng.uniform(0.55, 0.9)))
            continue
        gh, gw = glyph.shape
        y = (CH - gh) // 2 + baseline_jitter + rng.randint(-3, 3)
        x0 = int(x)
        y0 = int(y)
        x1 = min(CW, x0 + gw)
        y1 = min(CH, y0 + gh)
        if x1 > x0 and y1 > y0 and x0 >= 0 and y0 >= 0:
            gx1 = x1 - x0
            gy1 = y1 - y0
            patch = glyph[:gy1, :gx1]
            # Inclinaison légère (italic)
            if abs(slant) > 0.02:
                M = np.float32([[1, slant, -slant * gy1 / 2], [0, 1, 0]])
                patch = cv2.warpAffine(
                    patch, M, (gx1, gy1), flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=255
                )
            canvas[y0:y1, x0:x1] = np.minimum(canvas[y0:y1, x0:x1], patch)
        x += gw + spacing
        if x >= CW - 4:
            break

    # Légère rotation globale
    if rng.random() < 0.5:
        angle = rng.uniform(-2.5, 2.5)
        M = cv2.getRotationMatrix2D((CW / 2.0, CH / 2.0), angle, 1.0)
        bg = int(np.median(canvas))
        canvas = cv2.warpAffine(canvas, M, (CW, CH), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    if rng.random() < 0.25:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    if rng.random() < 0.25:
        kernel = np.ones((2, 2), np.uint8)
        canvas = cv2.erode(canvas, kernel, iterations=1) if rng.random() < 0.5 else \
            cv2.dilate(canvas, kernel, iterations=1)

    noise = np.random.normal(0, rng.uniform(2, 7), canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(canvas, (target_w, target_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Rendu polices (imprimé / calligraphique)
# ---------------------------------------------------------------------------
def _get_font_paths() -> list:
    paths = []
    win_dir = Path("C:/Windows/Fonts")
    if win_dir.exists():
        for fname in WIN_FONTS:
            p = win_dir / fname
            if p.exists():
                paths.append(str(p))
    for p in LINUX_FONTS:
        if Path(p).exists():
            paths.append(p)
    return paths


def _apply_elastic(img: np.ndarray, rng) -> np.ndarray:
    H, W = img.shape
    dx_map = cv2.GaussianBlur(
        (np.random.rand(H, W) * 2 - 1).astype(np.float32), (15, 15), 0
    ) * 8
    dy_map = cv2.GaussianBlur(
        (np.random.rand(H, W) * 2 - 1).astype(np.float32), (15, 15), 0
    ) * 8
    map_x, map_y = np.meshgrid(np.arange(W), np.arange(H))
    bg = int(np.median(img))
    return cv2.remap(
        img, (map_x + dx_map).astype(np.float32), (map_y + dy_map).astype(np.float32),
        interpolation=cv2.INTER_LINEAR, borderValue=bg
    )


def render_font_text(text: str, font_paths: list, target_h: int, target_w: int, rng):
    from PIL import Image, ImageDraw, ImageFont

    if not font_paths:
        return None
    H, W = target_h * 4, target_w * 4
    bg = rng.randint(228, 255)
    img = Image.new("L", (W, H), bg)
    draw = ImageDraw.Draw(img)
    fp = rng.choice(font_paths)
    size = rng.randint(int(H * 0.42), int(H * 0.72))
    font = None
    bbox = None
    for _ in range(8):
        try:
            font = ImageFont.truetype(fp, size=size)
            bbox = draw.textbbox((0, 0), text, font=font)
        except Exception:
            return None
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= W * 0.88:
            break
        size = int(size * (W * 0.86) / max(1, tw))
        if size < 30:
            return None
    if font is None or bbox is None:
        return None
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = rng.randint(16, max(17, W - tw - 16)) - bbox[0]
    y = (H - th) // 2 - bbox[1] + rng.randint(-8, 8)
    draw.text((x, y), text, fill=rng.randint(0, 55), font=font)
    arr = np.array(img, dtype=np.uint8)

    if rng.random() < 0.8:
        angle = rng.uniform(-5.5, 5.5)
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        arr = cv2.warpAffine(arr, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderValue=bg)
    if rng.random() < 0.22:
        pts1 = np.float32([[0, 0], [W, 0], [0, H], [W, H]])
        dx = rng.randint(0, int(W * 0.025))
        dy = rng.randint(0, int(H * 0.035))
        pts2 = np.float32([[dx, dy], [W - dx, rng.randint(0, max(1, dy))],
                           [0, H], [W, H]])
        M2 = cv2.getPerspectiveTransform(pts1, pts2)
        arr = cv2.warpPerspective(arr, M2, (W, H), borderValue=bg)
    if rng.random() < 0.25:
        arr = _apply_elastic(arr, rng)
    if rng.random() < 0.25:
        kernel = np.ones((2, 2), np.uint8)
        arr = cv2.erode(arr, kernel, iterations=1) if rng.random() < 0.5 else \
            cv2.dilate(arr, kernel, iterations=1)
    if rng.random() < 0.20:
        arr = cv2.GaussianBlur(arr, (3, 3), 0)
    noise = np.random.normal(0, rng.uniform(2, 8), arr.shape).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def render_opencv_text(text: str, target_h: int, target_w: int, rng) -> np.ndarray | None:
    H, W = target_h * 4, target_w * 4
    bg = rng.randint(228, 255)
    canvas = np.ones((H, W), dtype=np.uint8) * bg
    font = rng.choice([
        cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    ])
    thickness = rng.choice([2, 3, 4])
    (tw, th), _ = cv2.getTextSize(text, font, 1.0, thickness)
    if tw == 0 or th == 0:
        return None
    scale = min((W * 0.86) / tw, (H * 0.58) / th)
    if scale <= 0:
        return None
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = int(max(12, (W - tw) / 2 + rng.randint(-20, 20)))
    y = int((H + th) / 2 + rng.randint(-8, 8))
    cv2.putText(canvas, text, (x, y), font, scale, rng.randint(0, 55),
                thickness, cv2.LINE_AA)
    angle = rng.uniform(-4, 4)
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (W, H), borderValue=bg)
    noise = np.random.normal(0, rng.uniform(2, 6), canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(canvas, (target_w, target_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Génération des textes
# ---------------------------------------------------------------------------
def sample_text(rng) -> str:
    r = rng.random()
    if r < 0.08:
        # Caractère isolé
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'-"
        return rng.choice(alphabet)
    if r < 0.22:
        # Nombre ou code alphanumérique
        if rng.random() < 0.55:
            return rng.choice(NOMBRES)
        prefix = rng.choice(CODES_PREFIX)
        suffix = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 4)))
        code = f"{prefix}{suffix}"
        if rng.random() < 0.3:
            code = f"{code}-{rng.randint(10, 999)}"
        return code
    if r < 0.52:
        # Mot ou phrase du corpus
        if rng.random() < 0.30:
            return rng.choice(PHRASES)
        word = rng.choice(MOTS_FR + MOTS_EN)
        if rng.random() < 0.28:
            word2 = rng.choice(MOTS_FR + MOTS_EN)
            return f"{word} {word2}"
        return word
    # Chaîne aléatoire alphanumérique (couvre uniformément tout le charset)
    if rng.random() < 0.25:
        # Deux "mots" séparés par un espace
        n1 = rng.randint(2, 5)
        n2 = rng.randint(2, 5)
        a = "".join(rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(n1))
        b = "".join(rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(n2))
        return f"{a} {b}"
    length = rng.randint(3, 10)
    chars = []
    for _ in range(length):
        if rng.random() < 0.08:
            chars.append(rng.choice(".,;:!?'-"))
        elif rng.random() < 0.35:
            chars.append(rng.choice("0123456789"))
        elif rng.random() < 0.5:
            chars.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))
        else:
            chars.append(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    return "".join(chars)


def vary_case(text: str, rng) -> str:
    mode = rng.random()
    if mode < 0.30:
        return text.upper()
    if mode < 0.55:
        return text.lower()
    if mode < 0.75:
        return text.capitalize()
    return text


def generate_dataset(num_samples: int = 10000, params_path: str = "params.yaml",
                     seed: int = 42, out_dir: str | None = None):
    params = load_params(params_path)
    charset = params["data"]["charset"]
    allowed = set(charset)
    target_h = params["data"]["image_height"]
    target_w = params["data"]["image_width"]

    if out_dir is None:
        raw_dir = Path(params["data"]["raw_dir"])
    else:
        raw_dir = Path(out_dir)
    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np.random.seed(seed)
    banks = load_real_character_banks(Path("data"))
    font_paths = _get_font_paths()
    logger.info(f"{len(font_paths)} polices disponibles.")

    labels = {}
    stats = {"handwritten": 0, "font": 0, "opencv": 0}
    attempted = 0

    pbar = tqdm(total=num_samples, desc="Génération dataset")
    i = 0
    while len(labels) < num_samples:
        attempted += 1
        if attempted > num_samples * 20:
            raise RuntimeError("Impossible de générer suffisamment d'échantillons valides")
        text = sample_text(rng)
        text = "".join(c for c in text if c in allowed)
        text = " ".join(text.split())  # espaces normalisés
        if not text or len(text) > 16:
            continue
        if len(text) > 14 and rng.random() < 0.7:
            continue

        # Style de rendu
        use_handwriting = (
            all(c.isalnum() or c == " " for c in text)
            and rng.random() < 0.42
        )
        img = None
        if use_handwriting:
            try:
                # EMNIST Letters fusionne majuscules/minuscules : on cible le majuscule
                text = text.upper()
                img = render_handwritten(text, banks, target_h, target_w, rng)
            except Exception:
                img = None
            if img is not None:
                stats["handwritten"] += 1
        if img is None:
            styled_text = vary_case(text, rng)
            if rng.random() < 0.12 or not font_paths:
                img = render_opencv_text(styled_text, target_h, target_w, rng)
                if img is not None:
                    stats["opencv"] += 1
                    text = styled_text
            else:
                img = render_font_text(styled_text, font_paths, target_h, target_w, rng)
                if img is not None:
                    stats["font"] += 1
                    text = styled_text
        if img is None:
            continue

        filename = f"alnum_{i:05d}.png"
        cv2.imwrite(str(images_dir / filename), img)
        labels[filename] = text
        i += 1
        pbar.update(1)
    pbar.close()

    labels_file = raw_dir / "labels.json"
    with open(labels_file, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    logger.info(f"Dataset généré : {len(labels)} images dans '{images_dir}'")
    logger.info(f"Répartition des styles : {stats}")
    logger.info(f"Exemples : {list(labels.values())[:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    generate_dataset(num_samples=args.num_samples, seed=args.seed, out_dir=args.out_dir)
