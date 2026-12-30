"""
Entraînement alphanumérique du CRNN (lettres + chiffres + ponctuation) sur CPU.

Le modèle de départ est le CRNN existant (models/best_model.pt, entraîné sur chiffres).
Deux phases :
  1. head : le CNN (ResNet18) est gelé, ses features sont pré-calculées une fois
            (2 variantes augmentées pour le train) puis l'encodeur BiLSTM + CTC
            est entraîné rapidement sur ces features mises en cache.
  2. finetune : tout le réseau est dégelé et affiné end-to-end avec augmentation
            en ligne sur un sous-ensemble du train.
  3. finalize : évaluation test (pipeline d'inférence réel), démos, sauvegarde
            de models/best_model.pt + métriques JSON.

Exemples :
  python scripts/train_alphanumeric.py --phase head --head-epochs 15
  python scripts/train_alphanumeric.py --phase finetune --finetune-epochs 4 --finetune-samples 4000
  python scripts/train_alphanumeric.py --phase finalize
  python scripts/train_alphanumeric.py --phase all --head-epochs 15 --finetune-epochs 4
"""
import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import OCRDataset, collate_fn  # noqa: E402
from src.evaluate import calculate_accuracy, calculate_cer, calculate_wer  # noqa: E402
from src.models.crnn import CRNN  # noqa: E402
from src.models.ctc_decoder import CTCDecoder  # noqa: E402
from src.preprocessing import ImagePreprocessor  # noqa: E402

CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
CACHE_DIR = CHECKPOINT_DIR / "features"
BEST_HEAD = CHECKPOINT_DIR / "best_head.pt"
LAST_HEAD = CHECKPOINT_DIR / "last_head.pt"
BEST_FT = CHECKPOINT_DIR / "best_finetuned.pt"
LAST_FT = CHECKPOINT_DIR / "last_finetuned.pt"


def load_params(params_path: str = None) -> dict:
    if params_path is None:
        params_path = ROOT / "params.yaml"
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Datasets et augmentation
# ---------------------------------------------------------------------------
def augment_image(img: np.ndarray, seed: int) -> np.ndarray:
    """Augmentation légère et rapide d'une image 32x256 (uint8)."""
    rng = np.random.RandomState(seed)
    h, w = img.shape
    angle = rng.uniform(-3.0, 3.0)
    scale = rng.uniform(0.94, 1.06)
    shear = rng.uniform(-0.06, 0.06)
    tx = rng.uniform(-2.5, 2.5)
    ty = rng.uniform(-1.5, 1.5)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 1] += shear
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )
    # Contraste / luminosité
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-10, 10)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.rand() < 0.5:
        noise = rng.normal(0, rng.uniform(1.5, 5.0), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.rand() < 0.15:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


class SplitDataset(Dataset):
    """Dataset OCR à partir des splits, avec augmentation optionnelle."""

    def __init__(self, split: str, params: dict, augment: bool = False,
                 seed: int = 0, split_dir=None):
        data = params["data"]
        if split_dir is not None:
            split_dir = Path(split_dir)
        else:
            split_dir = Path(data["splits_dir"]) / split
        if not split_dir.is_absolute():
            split_dir = ROOT / split_dir
        self.base = OCRDataset(
            split_dir=str(split_dir),
            charset=data["charset"],
            img_height=data["image_height"],
            img_width=data["image_width"],
            transform=None,
            max_label_length=100,
        )
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base.samples[idx]
        img = self.base._load_image(sample["image_path"])
        if self.augment:
            seed = self.seed + idx * 9176 + self.epoch * 7919
            img = augment_image(img, seed)
        img = img.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).unsqueeze(0)
        tensor = (tensor - 0.5) / 0.5
        label, label_length = self.base._encode_text(sample["text"])
        return {
            "image": tensor,
            "label": label,
            "label_length": label_length,
            "text": sample["text"],
        }


# ---------------------------------------------------------------------------
# Décodage rapide (greedy) pour l'évaluation pendant l'entraînement
# ---------------------------------------------------------------------------
def fast_greedy_decode(log_probs: torch.Tensor, decoder: CTCDecoder):
    idxs = log_probs.argmax(dim=2).transpose(0, 1).cpu().numpy()
    texts = []
    for seq in idxs:
        chars = []
        prev = None
        for idx in seq:
            idx = int(idx)
            if idx == decoder.blank_idx:
                prev = idx
                continue
            if idx != prev:
                chars.append(decoder.idx_to_char.get(idx, "?"))
            prev = idx
        texts.append("".join(chars))
    probs = torch.exp(log_probs).max(dim=2).values.transpose(0, 1).cpu().numpy()
    confs = [float(p.mean() * 100.0) for p in probs]
    return texts, confs


def compute_metrics(preds, targets, confs=None):
    metrics = {
        "cer": round(calculate_cer(preds, targets), 4),
        "wer": round(calculate_wer(preds, targets), 4),
        "accuracy": round(calculate_accuracy(preds, targets), 4),
        "samples_evaluated": len(preds),
        "predictions_sample": [
            {"target": t, "predicted": p} for t, p in zip(targets[:10], preds[:10])
        ],
    }
    if confs:
        metrics["avg_confidence"] = round(float(np.mean(confs)), 2)
    return metrics


# ---------------------------------------------------------------------------
# Cache de features CNN
# ---------------------------------------------------------------------------
def build_feature_cache(model: CRNN, ds: SplitDataset, cache_path: Path,
                        device: torch.device, force: bool = False):
    T, C = 32, 512
    N = len(ds)
    if cache_path.exists() and not force:
        mm = np.memmap(cache_path, dtype=np.float16, mode="r", shape=(N, T, C))
        logger.info(f"Cache features existant (lecture seule) : {cache_path.name} ({N} samples)")
        return mm
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(cache_path, dtype=np.float16, mode="w+", shape=(N, T, C))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0,
                        collate_fn=collate_fn)
    model.cnn.eval()
    done = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Features {cache_path.stem}", leave=False):
            imgs = batch["images"].to(device)
            feats = model.cnn(imgs)  # [B, 512, 1, 32]
            feats = feats.squeeze(2).permute(0, 2, 1)  # [B, 32, 512]
            b = feats.size(0)
            mm[done:done + b] = feats.cpu().numpy().astype(np.float16)
            done += b
    mm.flush()
    logger.info(f"Cache features créé : {cache_path.name} ({N} samples)")
    return mm


def load_model_from_checkpoint(path: Path, device: torch.device) -> CRNN:
    model = CRNN.from_params(str(ROOT / "params.yaml")).to(device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    return model


# ---------------------------------------------------------------------------
# Phase 1 : entraînement de la tête (CNN gelé, features en cache)
# ---------------------------------------------------------------------------
def run_head_phase(args, params, device, decoder):
    charset = params["data"]["charset"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model = load_model_from_checkpoint(Path(args.init_model), device)
    for p in model.cnn.parameters():
        p.requires_grad = False
    model.cnn.eval()

    train_base = SplitDataset("train", params, augment=False)
    val_base = SplitDataset("val", params, augment=False)
    N_train = len(train_base)
    N_val = len(val_base)

    train_v0 = SplitDataset("train", params, augment=True, seed=1001)
    train_v1 = SplitDataset("train", params, augment=True, seed=1002)
    caches = []
    for variant, ds in enumerate((train_v0, train_v1)):
        caches.append(build_feature_cache(
            model, ds, CACHE_DIR / f"train_v{variant}.dat", device,
            force=args.rebuild_cache
        ))
    val_cache = build_feature_cache(
        model, val_base, CACHE_DIR / "val.dat", device, force=args.rebuild_cache
    )

    # Labels et longueurs (identiques pour les deux variantes)
    train_labels = [train_base.base._encode_text(s["text"]) for s in train_base.base.samples]
    val_labels = [val_base.base._encode_text(s["text"]) for s in val_base.base.samples]

    head_params = list(model.projection.parameters()) + list(model.rnn.parameters())
    optimizer = optim.Adam(head_params, lr=args.head_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.head_epochs, eta_min=1e-5
    )
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    start_epoch = 1
    best_cer = float("inf")
    if args.resume and LAST_HEAD.exists():
        ckpt = torch.load(LAST_HEAD, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        # Si le checkpoint provient d'un run avec un T_max différent, on
        # recalcule le LR courant avec le T_max demandé (sinon le cosine
        # resterait bloqué sur l'ancien cycle).
        scheduler.T_max = args.head_epochs
        scheduler.base_lrs = [args.head_lr for _ in optimizer.param_groups]
        if scheduler.last_epoch > 0:
            progress = min(1.0, scheduler.last_epoch / max(1, scheduler.T_max))
            factor = (1.0 + math.cos(math.pi * progress)) / 2.0
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = scheduler.eta_min + (base_lr - scheduler.eta_min) * factor
        start_epoch = ckpt.get("epoch", 0) + 1
        best_cer = ckpt.get("best_cer", float("inf"))
        if BEST_HEAD.exists():
            best_cer = min(best_cer, torch.load(BEST_HEAD, map_location=device).get("val_cer", best_cer))
        logger.info(f"Reprise head à l'epoch {start_epoch}, best CER={best_cer:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}")

    def eval_val_cache():
        model.eval()
        preds, confs, targets = [], [], []
        with torch.no_grad():
            for start in range(0, N_val, 64):
                idxs = list(range(start, min(start + 64, N_val)))
                feats = torch.from_numpy(
                    np.stack([val_cache[i] for i in idxs], axis=0).astype(np.float32)
                ).permute(1, 0, 2).to(device)
                logits = model.rnn(model.projection(feats))
                log_probs = nn.functional.log_softmax(logits, dim=2)
                texts, cs = fast_greedy_decode(log_probs, decoder)
                preds.extend(texts)
                confs.extend(cs)
                targets.extend([val_base.base.samples[i]["text"] for i in idxs])
        return compute_metrics(preds, targets, confs)

    for epoch in range(start_epoch, args.head_epochs + 1):
        epoch_start = time.time()
        model.cnn.eval()
        model.projection.train()
        model.rnn.train()

        # Mélange des deux variantes augmentées (une copie par sample et par epoch)
        rng = np.random.RandomState(args.seed + epoch * 37)
        variants = (rng.rand(N_train) < 0.5).astype(np.int64)
        order = rng.permutation(N_train)
        batch_size = args.batch_size
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(range(0, N_train, batch_size), desc=f"Head epoch {epoch}", leave=False)
        for start in pbar:
            idxs = order[start:start + batch_size]
            feats_list = []
            for i in idxs:
                v = int(variants[i])
                feats_list.append(caches[v][i])
            feats = torch.from_numpy(np.stack(feats_list, axis=0).astype(np.float32))
            feats = feats.permute(1, 0, 2).to(device)  # [T, B, 512]

            labels = [train_labels[i][0] for i in idxs]
            lengths = torch.tensor([train_labels[i][1] for i in idxs], dtype=torch.long)
            labels_concat = torch.cat(labels).to(device)

            optimizer.zero_grad()
            logits = model.rnn(model.projection(feats))
            log_probs = nn.functional.log_softmax(logits, dim=2)
            T_len, B, _ = log_probs.shape
            loss = criterion(
                log_probs, labels_concat,
                torch.full((B,), T_len, dtype=torch.long), lengths
            )
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        pbar.close()
        scheduler.step()

        val_metrics = eval_val_cache()
        val_cer = val_metrics["cer"]
        dt = time.time() - epoch_start
        lr_now = scheduler.get_last_lr()[0]
        logger.info(
            f"[HEAD {epoch:02d}/{args.head_epochs}] {dt:.1f}s | "
            f"loss={total_loss / max(1, n_batches):.4f} | "
            f"val CER={val_cer * 100:.2f}% | WER={val_metrics['wer'] * 100:.2f}% | "
            f"Acc={val_metrics['accuracy'] * 100:.2f}% | lr={lr_now:.6f}"
        )
        print(
            f"[HEAD {epoch:02d}/{args.head_epochs}] {dt:.1f}s | "
            f"loss={total_loss / max(1, n_batches):.4f} | "
            f"val CER={val_cer * 100:.2f}% | WER={val_metrics['wer'] * 100:.2f}% | "
            f"Acc={val_metrics['accuracy'] * 100:.2f}% | lr={lr_now:.6f}",
            flush=True,
        )

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_cer": val_cer,
            "val_wer": val_metrics["wer"],
            "val_acc": val_metrics["accuracy"],
            "best_cer": best_cer,
            "charset": charset,
        }
        torch.save(state, LAST_HEAD)
        if val_cer < best_cer:
            best_cer = val_cer
            state["best_cer"] = best_cer
            torch.save(state, BEST_HEAD)
            logger.info(f"Nouveau meilleur head : val CER={best_cer * 100:.2f}%")
            print(f"  -> best_head.pt saved (val CER={best_cer * 100:.2f}%)", flush=True)
        del state
        gc.collect()

    return best_cer


# ---------------------------------------------------------------------------
# Phase 2 : fine-tuning end-to-end
# ---------------------------------------------------------------------------
def evaluate_full_model(model: CRNN, dataset: SplitDataset, decoder: CTCDecoder,
                        device: torch.device, batch_size: int = 32):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_fn)
    preds, confs, targets = [], [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["images"].to(device)
            log_probs = model(imgs)
            texts, cs = fast_greedy_decode(log_probs, decoder)
            preds.extend(texts)
            confs.extend(cs)
            targets.extend(batch["texts"])
    return compute_metrics(preds, targets, confs), preds, targets


def run_finetune_phase(args, params, device, decoder):
    charset = params["data"]["charset"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    init_path = Path(args.init_model) if args.init_model else BEST_HEAD
    if not init_path.exists():
        init_path = Path(args.base_model)
    model = load_model_from_checkpoint(init_path, device)
    logger.info(f"Fine-tuning depuis {init_path}")

    train_ds = SplitDataset("train", params, augment=True, seed=5000,
                            split_dir=getattr(args, "train_dir", None))
    val_ds = SplitDataset("val", params, augment=False,
                          split_dir=getattr(args, "val_dir", None))
    N_train = len(train_ds)
    logger.info(f"Finetune datasets : train={N_train} images | val={len(val_ds)} images")

    cnn_params, head_params = [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        if name.startswith("cnn."):
            cnn_params.append(p)
        else:
            head_params.append(p)

    optimizer = optim.Adam([
        {"params": cnn_params, "lr": args.ft_lr * 0.4},
        {"params": head_params, "lr": args.ft_lr},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.finetune_epochs, eta_min=1e-6
    )
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    start_epoch = 1
    best_cer = float("inf")
    if args.resume and LAST_FT.exists():
        ckpt = torch.load(LAST_FT, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scheduler.T_max = args.finetune_epochs
        scheduler.base_lrs = [args.ft_lr * (0.4 if i == 0 else 1.0)
                              for i in range(len(optimizer.param_groups))]
        if scheduler.last_epoch > 0:
            progress = min(1.0, scheduler.last_epoch / max(1, scheduler.T_max))
            factor = (1.0 + math.cos(math.pi * progress)) / 2.0
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = scheduler.eta_min + (base_lr - scheduler.eta_min) * factor
        start_epoch = ckpt.get("epoch", 0) + 1
        best_cer = ckpt.get("best_cer", float("inf"))
        if BEST_FT.exists():
            best_cer = min(best_cer, torch.load(BEST_FT, map_location=device).get("val_cer", best_cer))
        if args.new_lr_cycle:
            remaining = max(1, args.finetune_epochs - start_epoch + 1)
            for group in optimizer.param_groups:
                group["lr"] = group.get("initial_lr", group["lr"])
            optimizer.param_groups[0]["lr"] = args.ft_lr * 0.4
            optimizer.param_groups[1]["lr"] = args.ft_lr
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining, eta_min=1e-6
            )
            logger.info(f"Nouveau cycle LR finetune : {remaining} epochs, lr={args.ft_lr}")
        logger.info(f"Reprise finetune à l'epoch {start_epoch}, best CER={best_cer:.4f}")

    for epoch in range(start_epoch, args.finetune_epochs + 1):
        epoch_start = time.time()
        model.train()
        train_ds.epoch = epoch
        rng = np.random.RandomState(args.seed + epoch * 101)
        indices = rng.permutation(N_train)
        if args.finetune_samples and args.finetune_samples < N_train:
            indices = indices[:args.finetune_samples]

        batch_size = args.batch_size
        total_loss = 0.0
        n_batches = 0
        pbar = tqdm(range(0, len(indices), batch_size),
                    desc=f"Finetune epoch {epoch}", leave=False)
        for start in pbar:
            batch_idxs = indices[start:start + batch_size]
            items = [train_ds[int(i)] for i in batch_idxs]
            batch = collate_fn(items)
            imgs = batch["images"].to(device)
            labels = batch["labels"].to(device)
            label_lengths = batch["label_lengths"]

            optimizer.zero_grad()
            log_probs = model(imgs)
            T_len, B, _ = log_probs.shape
            loss = criterion(
                log_probs, labels,
                torch.full((B,), T_len, dtype=torch.long), label_lengths
            )
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        pbar.close()
        scheduler.step()

        val_metrics, _, _ = evaluate_full_model(model, val_ds, decoder, device)
        val_cer = val_metrics["cer"]
        dt = time.time() - epoch_start
        lr_now = scheduler.get_last_lr()[0]
        msg = (
            f"[FINETUNE {epoch:02d}/{args.finetune_epochs}] {dt:.1f}s | "
            f"loss={total_loss / max(1, n_batches):.4f} | "
            f"val CER={val_cer * 100:.2f}% | WER={val_metrics['wer'] * 100:.2f}% | "
            f"Acc={val_metrics['accuracy'] * 100:.2f}% | lr={lr_now:.6f}"
        )
        logger.info(msg)
        print(msg, flush=True)

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_cer": val_cer,
            "val_wer": val_metrics["wer"],
            "val_acc": val_metrics["accuracy"],
            "best_cer": best_cer,
            "charset": charset,
        }
        torch.save(state, LAST_FT)
        if val_cer < best_cer:
            best_cer = val_cer
            state["best_cer"] = best_cer
            torch.save(state, BEST_FT)
            logger.info(f"Nouveau meilleur finetune : val CER={best_cer * 100:.2f}%")
            print(f"  -> best_finetuned.pt saved (val CER={best_cer * 100:.2f}%)", flush=True)
        del state
        gc.collect()

    return best_cer


# ---------------------------------------------------------------------------
# Phase 3 : évaluation finale + sauvegarde du modèle d'inférence
# ---------------------------------------------------------------------------
def preprocess_like_inference(img_gray: np.ndarray, preprocessor: ImagePreprocessor):
    gray = preprocessor.to_grayscale(img_gray)
    lines = preprocessor.segment_lines(gray)
    outputs = []
    for line in lines:
        proc = preprocessor.preprocess_image(line, enhance_contrast=True)
        norm = proc.astype(np.float32) / 255.0
        t = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
        t = (t - 0.5) / 0.5
        outputs.append((t, proc))
    return outputs


def predict_gray_image(model: CRNN, img_gray: np.ndarray,
                       preprocessor: ImagePreprocessor, decoder: CTCDecoder,
                       device: torch.device, use_beam_search: bool = False):
    items = preprocess_like_inference(img_gray, preprocessor)
    texts, confs = [], []
    with torch.no_grad():
        for tensor, _ in items:
            log_probs = model(tensor.to(device))
            if use_beam_search:
                results = decoder.decode_batch(log_probs, use_beam_search=True, beam_width=5)
                res = results[0]
                if res.text.strip():
                    texts.append(res.text.strip())
                    confs.append(res.confidence)
            else:
                ts, cs = fast_greedy_decode(log_probs, decoder)
                if ts[0].strip():
                    texts.append(ts[0].strip())
                    confs.append(cs[0])
    return "\n".join(texts), (float(np.mean(confs)) if confs else 0.0)


def run_finalize_phase(args, params, device, decoder):
    charset = params["data"]["charset"]
    model_path = Path(args.model_to_finalize) if args.model_to_finalize else (
        BEST_FT if BEST_FT.exists() else BEST_HEAD
    )
    model = load_model_from_checkpoint(model_path, device)
    model.eval()
    logger.info(f"Finalisation depuis {model_path}")

    # Backup du modèle chiffres v1
    best_path = ROOT / params["training"]["best_model_path"]
    digits_backup = CHECKPOINT_DIR / "best_model_digits_v1.pt"
    if best_path.exists() and not digits_backup.exists():
        shutil.copy2(best_path, digits_backup)
        logger.info(f"Backup ancien modèle : {digits_backup}")

    # Sauvegarde du checkpoint d'inférence
    ckpt = torch.load(model_path, map_location="cpu")
    best_cer = ckpt.get("val_cer", None) if isinstance(ckpt, dict) else None
    payload = {
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "model_state_dict": model.state_dict(),
        "val_cer": best_cer,
        "val_wer": ckpt.get("val_wer") if isinstance(ckpt, dict) else None,
        "val_acc": ckpt.get("val_acc") if isinstance(ckpt, dict) else None,
        "charset": charset,
    }
    torch.save(payload, str(best_path))
    logger.info(f"Modèle sauvegardé : {best_path} ({best_path.stat().st_size / 1e6:.1f} MB)")

    # Évaluation test end-to-end sur les images raw avec le preprocessing d'inférence
    split_dir = Path(getattr(args, "test_dir", None) or (Path(params["data"]["splits_dir"]) / "test"))
    if not split_dir.is_absolute():
        split_dir = ROOT / split_dir
    raw_dir = Path(params["data"]["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = ROOT / raw_dir
    labels_path = split_dir / "labels.json"
    with open(labels_path, "r", encoding="utf-8") as f:
        test_labels = json.load(f)
    preprocessor = ImagePreprocessor(
        target_height=params["data"]["image_height"],
        target_width=params["data"]["image_width"],
        denoise=True,
    )

    def _evaluate_dir(eval_dir: Path, labels: dict, desc: str):
        targs, prds, cfs = [], [], []
        t_start = time.time()
        for fname, text in tqdm(labels.items(), desc=desc):
            raw_candidates = [raw_dir / "images" / fname, eval_dir / "images" / fname]
            img_path = next((p for p in raw_candidates if p.exists()), None)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            pred, conf = predict_gray_image(model, img, preprocessor, decoder, device)
            targs.append(text)
            prds.append(pred)
            cfs.append(conf)
        met = compute_metrics(prds, targs, cfs)
        logger.info(
            f"{desc} ({time.time() - t_start:.0f}s) : CER={met['cer'] * 100:.2f}% | "
            f"WER={met['wer'] * 100:.2f}% | Acc={met['accuracy'] * 100:.2f}%"
        )
        return met

    test_metrics = _evaluate_dir(split_dir, test_labels, "Test end-to-end")
    print(
        f"TEST: CER={test_metrics['cer'] * 100:.2f}% WER={test_metrics['wer'] * 100:.2f}% "
        f"ACC={test_metrics['accuracy'] * 100:.2f}% avg_conf={test_metrics.get('avg_confidence')}",
        flush=True,
    )
    with open(ROOT / "models" / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    extra_metrics = None
    if getattr(args, "extra_test_dir", None):
        extra_dir = Path(args.extra_test_dir)
        if not extra_dir.is_absolute():
            extra_dir = ROOT / extra_dir
        extra_labels_path = extra_dir / "labels.json"
        if extra_labels_path.exists():
            with open(extra_labels_path, "r", encoding="utf-8") as f:
                extra_labels = json.load(f)
            extra_metrics = _evaluate_dir(extra_dir, extra_labels, "Test cursive")
            print(
                f"CURSIVE TEST: CER={extra_metrics['cer'] * 100:.2f}% "
                f"WER={extra_metrics['wer'] * 100:.2f}% ACC={extra_metrics['accuracy'] * 100:.2f}% "
                f"samples={extra_metrics['samples_evaluated']}",
                flush=True,
            )
            with open(ROOT / "models" / "evaluation_cursive.json", "w", encoding="utf-8") as f:
                json.dump(extra_metrics, f, indent=2, ensure_ascii=False)

    # Démos sur des images générées (style interface / documents)
    demos = {}
    demo_texts = [
        "HELLO OCR", "Smart OCR 2026", "Bonjour Monde", "2026", "007",
        "REF-001", "Bonjour, Monde!", "BIENVENUE 2026", "Total 120",
    ]
    for text in demo_texts:
        H, W = 44, 352  # ratio 8:1, proche des images d'entraînement
        canvas = np.ones((H, W), dtype=np.uint8) * 245
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, 1.0, thickness)
        scale = min((W * 0.82) / max(1, tw), (H * 0.60) / max(1, th))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        org = ((W - tw) // 2, (H + th) // 2)
        cv2.putText(canvas, text, org, font, scale, 20, thickness, cv2.LINE_AA)
        pred, conf = predict_gray_image(model, canvas, preprocessor, decoder, device)
        demos[text] = {"predicted": pred, "confidence": round(conf, 1)}
        print(f"DEMO '{text}' -> '{pred}' ({conf:.1f}%)", flush=True)
    with open(ROOT / "models" / "demo_predictions.json", "w", encoding="utf-8") as f:
        json.dump(demos, f, indent=2, ensure_ascii=False)

    # Fichiers de métriques / métadonnées
    metrics_path = ROOT / "models" / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    def _count_samples(directory):
        if not directory:
            return None
        p = Path(directory)
        if not p.is_absolute():
            p = ROOT / p
        lp = p / "labels.json"
        if not lp.exists():
            return None
        try:
            return len(json.loads(lp.read_text(encoding="utf-8")))
        except Exception:
            return None

    train_samples = _count_samples(getattr(args, "train_dir", None)) or 8000
    val_samples = _count_samples(getattr(args, "val_dir", None)) or 1000
    metrics.update({
        "best_val_cer": best_cer,
        "test_cer": test_metrics["cer"],
        "test_wer": test_metrics["wer"],
        "test_accuracy": test_metrics["accuracy"],
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_metrics.get("samples_evaluated", 0),
        "dataset": "Alphanumeric OCR (MNIST + EMNIST Letters + polices systeme) + mots manuscrits/cursifs",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    if extra_metrics is not None:
        metrics.update({
            "cursive_test_cer": extra_metrics["cer"],
            "cursive_test_wer": extra_metrics["wer"],
            "cursive_test_accuracy": extra_metrics["accuracy"],
            "cursive_test_samples": extra_metrics.get("samples_evaluated", 0),
        })
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    metadata = {
        "model_name": "CRNN",
        "backbone": "resnet18",
        "version": "2.1.0",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Alphanumeric OCR (MNIST 0-9 + EMNIST Letters + polices systeme) + mots manuscrits/cursifs",
        "charset_size": len(charset),
        "num_classes": len(charset) + 1,
        "best_val_cer": f"{(best_cer or 0) * 100:.2f}%",
        "test_cer": f"{test_metrics['cer'] * 100:.2f}%",
        "test_accuracy": f"{test_metrics['accuracy'] * 100:.2f}%",
        "status": "production-ready",
    }
    with open(ROOT / "models" / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info("Finalisation terminée.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["head", "finetune", "finalize", "all"], default="all")
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=4)
    parser.add_argument("--finetune-samples", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--ft-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--new-lr-cycle", action="store_true",
                        help="À la reprise finetune, redémarre un cycle cosine complet")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--base-model", default=str(ROOT / "models" / "best_model.pt"))
    parser.add_argument("--init-model", default=str(ROOT / "models" / "best_model.pt"))
    parser.add_argument("--model-to-finalize", default=None)
    parser.add_argument("--train-dir", default=None,
                        help="Répertoire train alternatif (images + labels.json), ex. data/ft_mix/train")
    parser.add_argument("--val-dir", default=None,
                        help="Répertoire val alternatif (images + labels.json), ex. data/ft_mix/val")
    parser.add_argument("--test-dir", default=None,
                        help="Répertoire test alternatif pour finalize")
    parser.add_argument("--extra-test-dir", default=None,
                        help="Répertoire de test supplémentaire (ex. cursive) évalué dans finalize")
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.num_threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = load_params(str(ROOT / "params.yaml"))
    decoder = CTCDecoder(charset=params["data"]["charset"])
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Phase={args.phase} device={device} threads={torch.get_num_threads()}")

    if args.phase in ("head", "all"):
        run_head_phase(args, params, device, decoder)
    if args.phase in ("finetune", "all"):
        # Après la phase head, le meilleur modèle de départ est best_head.pt
        if args.phase == "all":
            args.init_model = str(BEST_HEAD)
        run_finetune_phase(args, params, device, decoder)
    if args.phase in ("finalize", "all"):
        run_finalize_phase(args, params, device, decoder)


if __name__ == "__main__":
    main()
