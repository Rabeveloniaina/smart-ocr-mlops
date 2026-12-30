import cv2
import json
import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from loguru import logger
from tqdm import tqdm


def load_params(params_path: str = "params.yaml") -> Dict[str, Any]:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ImagePreprocessor:
    def __init__(
        self,
        target_height: int = 32,
        target_width: int = 256,
        denoise: bool = True
    ):
        self.target_height = target_height
        self.target_width = target_width
        self.denoise = denoise

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return image.copy()

    @staticmethod
    def _ink_mask(gray: np.ndarray) -> np.ndarray:
        """Masque binaire de l'encre, robuste aux fonds papier froissé/dégradés.

        Soustrait le fond local (flou gaussien) au gris, puis seuille le contraste
        positif par Otsu : les plis larges et les variations de luminosité sont ignorés.
        """
        h, w = gray.shape
        sigma = max(5.0, min(h, w) / 60.0)
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
        diff = cv2.subtract(bg, gray)
        otsu_t, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(otsu_t), 12.0)
        return (diff > thr).astype(np.uint8) * 255

    def _estimate_skew_angle(self, gray: np.ndarray) -> float:
        """Estime l'inclinaison du texte (degrés, convention OpenCV) pour le redresser.

        Maximise la variance de la projection horizontale de l'encre (profil de lignes
        le plus contrasté) sur une version réduite du masque d'encre.
        """
        h, w = gray.shape
        if min(h, w) < 40:
            return 0.0
        max_dim = 360
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = gray
        mask = self._ink_mask(small)
        if (mask > 0).mean() < 0.002:
            return 0.0
        sh, sw = mask.shape
        center = (sw / 2.0, sh / 2.0)

        def _score(angle: float) -> float:
            m = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(mask, m, (sw, sh), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            proj = (rot > 0).sum(axis=1).astype(np.float32)
            return float(np.sum(proj ** 2))

        best_angle, best_score = 0.0, -1.0
        for angle in np.arange(-20.0, 20.01, 1.0):
            sc = _score(float(angle))
            if sc > best_score:
                best_angle, best_score = float(angle), sc
        for angle in np.arange(best_angle - 1.0, best_angle + 1.001, 0.25):
            if angle < -20.0 or angle > 20.0:
                continue
            sc = _score(float(angle))
            if sc > best_score:
                best_angle, best_score = float(angle), sc
        return best_angle

    @staticmethod
    def _rotate_bound(img: np.ndarray, angle: float, border_value: int) -> np.ndarray:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])
        new_w = int(round(h * sin + w * cos))
        new_h = int(round(h * cos + w * sin))
        M[0, 2] += new_w / 2.0 - w / 2.0
        M[1, 2] += new_h / 2.0 - h / 2.0
        return cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)

    def segment_lines(self, gray: np.ndarray) -> List[np.ndarray]:
        h, w = gray.shape
        if h <= self.target_height * 1.5:
            return [gray]

        # Redressement du texte incliné (manuscrit photographié) avant projection
        angle = self._estimate_skew_angle(gray)
        working = gray
        if abs(angle) >= 0.5:
            bg_val = int(np.median(gray))
            working = self._rotate_bound(gray, angle, bg_val)
        h, w = working.shape

        mask = self._ink_mask(working)
        proj = (mask > 0).sum(axis=1).astype(np.float32)
        max_proj = float(np.max(proj)) if len(proj) > 0 else 0.0
        if max_proj <= 0:
            return [gray]

        # Lissage léger de la projection (comble les trous fins des accents/jambages)
        k = max(3, int(round(h * 0.012)))
        kernel = np.ones(k, dtype=np.float32) / k
        proj_s = np.convolve(proj, kernel, mode="same")
        threshold_val = max(w * 0.004, max_proj * 0.03)
        active = proj_s > threshold_val

        raw_ranges = []
        in_line = False
        start_y = 0
        margin = max(2, int(round(h * 0.004)))
        for y, is_act in enumerate(active):
            if is_act and not in_line:
                in_line = True
                start_y = max(0, y - margin)
            elif not is_act and in_line:
                in_line = False
                end_y = min(h, y + margin)
                if end_y - start_y >= 10:
                    raw_ranges.append((start_y, end_y))
        if in_line and (h - start_y >= 10):
            raw_ranges.append((start_y, h))
        if not raw_ranges:
            return [gray]

        # Le lissage de projection a déjà comblé les micro-trous : on ne fusionne
        # que les bandes qui se chevauchent (sinon on perdrait deux lignes voisines).
        merge_gap = max(1, int(round(h * 0.002)))
        line_ranges = [list(raw_ranges[0])]
        for sy, ey in raw_ranges[1:]:
            if sy - line_ranges[-1][1] <= merge_gap:
                line_ranges[-1][1] = max(line_ranges[-1][1], ey)
            else:
                line_ranges.append([sy, ey])

        # Filtre le bruit résiduel et les traits décoratifs (vague, flèche) :
        # une ligne de texte est large et/ou dense.
        filtered = []
        for sy, ey in line_ranges:
            if ey - sy < 12:
                continue
            band = mask[sy:ey] > 0
            cols = np.where(band.any(axis=0))[0]
            if cols.size == 0:
                continue
            ink_w = int(cols[-1] - cols[0] + 1)
            ink_px = int(band.sum())
            density = ink_px / max(1.0, float(ink_w * (ey - sy)))
            iw_ratio = ink_w / float(w)
            if iw_ratio < 0.25 or (iw_ratio < 0.40 and density < 0.105):
                continue
            filtered.append((sy, ey))
        line_ranges = filtered
        if len(line_ranges) <= 1:
            return [gray]

        pad_y = max(2, int(round(h * 0.004)))
        pad_x = max(3, int(round(w * 0.015)))
        lines = []
        for sy, ey in line_ranges:
            y0 = max(0, sy - pad_y)
            y1 = min(h, ey + pad_y)
            band = mask[max(0, sy):min(h, ey)] > 0
            cols = np.where(band.any(axis=0))[0]
            if cols.size > 0:
                x0 = max(0, int(cols[0]) - pad_x)
                x1 = min(w, int(cols[-1]) + pad_x + 1)
            else:
                x0, x1 = 0, w
            lines.append(working[y0:y1, x0:x1])
        return lines

    def segment_words(self, line_img: np.ndarray) -> List[np.ndarray]:
        """Découpe une ligne de texte en mots via la projection verticale de l'encre.

        Retourne [line_img] si un seul mot (ou aucun) est détecté.
        """
        gray = self.to_grayscale(line_img)
        h, w = gray.shape
        if h == 0 or w == 0:
            return [line_img]
        # Images déjà normalisées à la taille modèle (32x256) : le CRNN lit la ligne
        # entière correctement, la découpe en mots sur si peu de hauteur serait bruyante.
        if h == self.target_height and w == self.target_width:
            return [line_img]

        mask = self._ink_mask(gray)
        ink_cols = (mask > 0).sum(axis=0).astype(np.float32)
        threshold = max(1.0, h * 0.03)
        active = ink_cols > threshold

        runs = []
        in_run = False
        sx = 0
        for x in range(w):
            if active[x] and not in_run:
                in_run = True
                sx = x
            elif not active[x] and in_run:
                in_run = False
                runs.append((sx, x))
        if in_run:
            runs.append((sx, w))
        if not runs:
            return [line_img]

        # Fusionne les petits espaces intra-mot ; garde les vrais espaces entre mots
        # (un espace entre mots vaut ~0.18-0.35 hauteur de ligne, un inter-lettre <0.1)
        gap_thresh = max(5, int(round(h * 0.18)))
        merged = [list(runs[0])]
        for rsx, rex in runs[1:]:
            if rsx - merged[-1][1] < gap_thresh:
                merged[-1][1] = max(merged[-1][1], rex)
            else:
                merged.append([rsx, rex])

        min_word_w = max(3, int(h * 0.08))
        merged = [m for m in merged if m[1] - m[0] >= min_word_w]
        if len(merged) <= 1:
            return [line_img]

        pad = max(2, int(h * 0.12))
        words = []
        for wsx, wex in merged:
            x0 = max(0, wsx - pad)
            x1 = min(w, wex + pad)
            words.append(gray[:, x0:x1])
        return words

    def preprocess_image(self, image: np.ndarray, enhance_contrast: bool = True,
                         center: bool = False) -> np.ndarray:
        gray = self.to_grayscale(image)

        if self.denoise:
            gray = cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=7, searchWindowSize=21)

        if enhance_contrast:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        h, w = gray.shape
        if h == 0 or w == 0:
            return np.ones((self.target_height, self.target_width), dtype=np.uint8) * 255

        aspect_ratio = w / h
        new_w = int(self.target_height * aspect_ratio)

        if new_w > self.target_width:
            return cv2.resize(gray, (self.target_width, self.target_height), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(gray, (new_w, self.target_height), interpolation=cv2.INTER_AREA)
            final_image = np.ones((self.target_height, self.target_width), dtype=np.uint8) * 255
            if center:
                x0 = max(0, (self.target_width - new_w) // 2)
                final_image[:, x0:x0 + new_w] = resized
            else:
                final_image[:, :new_w] = resized
            return final_image

    def preprocess_from_path(self, image_path: str) -> np.ndarray:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        return self.preprocess_image(img)

    def preprocess_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image bytes")
        return self.preprocess_image(img)


def run_preprocessing_pipeline(params_path: str = "params.yaml"):
    params = load_params(params_path)
    raw_dir = Path(params["data"]["raw_dir"])
    processed_dir = Path(params["data"]["processed_dir"])

    target_h = params["data"]["image_height"]
    target_w = params["data"]["image_width"]

    raw_images_dir = raw_dir / "images"
    raw_labels_path = raw_dir / "labels.json"
    out_images_dir = processed_dir / "images"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_path = processed_dir / "labels.json"

    if not raw_labels_path.exists():
        logger.warning(f"Missing labels file: {raw_labels_path}")
        return

    with open(raw_labels_path, "r", encoding="utf-8") as f:
        labels_dict = json.load(f)

    preprocessor = ImagePreprocessor(target_height=target_h, target_width=target_w)
    processed_labels = {}

    logger.info(f"Preprocessing {len(labels_dict)} images...")
    for filename, text in tqdm(labels_dict.items()):
        src_path = raw_images_dir / filename
        if not src_path.exists():
            continue
        try:
            processed_img = preprocessor.preprocess_from_path(str(src_path))
            cv2.imwrite(str(out_images_dir / filename), processed_img)
            processed_labels[filename] = text
        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")

    with open(out_labels_path, "w", encoding="utf-8") as f:
        json.dump(processed_labels, f, ensure_ascii=False, indent=2)

    logger.info(f"Preprocessing complete: {len(processed_labels)} images saved to {processed_dir}")


if __name__ == "__main__":
    run_preprocessing_pipeline()
