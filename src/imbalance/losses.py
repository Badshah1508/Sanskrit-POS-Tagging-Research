"""Balanced loss functions and training loops for Transformers and BiLSTM-CRF."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup

from src.data_preparation.dataset import TARGET_TAGS, TAG2ID
from src.evaluation.evaluator import evaluate_predictions
from src.models.bilstm_crf import BiLSTMCRF, SequenceTaggingDataset, collate_sequences
from src.models.transformer_tagger import TransformerTagger, WordTokenClassificationDataset
from src.training.trainer import decode_bilstm_predictions, setup_logger


def compute_class_weights(
    train_df: pd.DataFrame,
    target_tags: list[str] = TARGET_TAGS,
    cap: float = 10.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute normalized inverse-frequency class weights from source training labels only.

    Formula: w_c = N / (K_active * N_c), normalized so mean active weight = 1.0,
    and capped at `cap` to prevent gradient instability on very rare tags.
    Absent classes (N_c == 0) receive weight 1.0 (they never appear in training targets).
    """
    counts = {t: 0 for t in target_tags}
    total_tokens = 0
    for tags in train_df["tags"]:
        for t in tags:
            if t in counts:
                counts[t] += 1
                total_tokens += 1

    active_classes = sum(1 for c in counts.values() if c > 0)
    raw_weights = {}
    for t in target_tags:
        n_c = counts[t]
        if n_c > 0:
            raw_weights[t] = total_tokens / (active_classes * n_c)
        else:
            raw_weights[t] = 0.0

    active_vals = [w for w in raw_weights.values() if w > 0]
    mean_active = float(np.mean(active_vals)) if active_vals else 1.0

    norm_weights = {}
    for t in target_tags:
        if raw_weights[t] > 0:
            w = min(raw_weights[t] / mean_active, cap)
            norm_weights[t] = float(w)
        else:
            norm_weights[t] = 1.0

    weight_tensor = torch.tensor([norm_weights[t] for t in target_tags], dtype=torch.float32)
    return weight_tensor, norm_weights


class TokenFocalLoss(nn.Module):
    """Multi-class Focal Loss for token classification, ignoring padding/subwords (-100)."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, L, C], targets: [B, L]
        num_classes = logits.size(-1)
        flat_logits = logits.view(-1, num_classes)
        flat_targets = targets.view(-1)

        valid_mask = flat_targets != self.ignore_index
        if not valid_mask.any():
            return flat_logits.sum() * 0.0

        valid_logits = flat_logits[valid_mask]
        valid_targets = flat_targets[valid_mask]

        log_probs = F.log_softmax(valid_logits, dim=-1)
        probs = torch.exp(log_probs)

        target_log_probs = log_probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - target_probs).pow(self.gamma)
        loss = -focal_factor * target_log_probs

        if self.alpha is not None:
            alpha = self.alpha.to(valid_logits.device)
            alpha_t = alpha.gather(0, valid_targets)
            loss = alpha_t * loss

        return loss.mean()


def train_transformer_balanced(
    tagger: TransformerTagger,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    loss_type: str = "ce",
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
    sentence_weights: list[float] | None = None,
    save_checkpoint: bool = True,
) -> tuple[TransformerTagger, dict[str, Any], pd.DataFrame]:
    """Train TransformerTagger with CE, Weighted CE, Focal Loss, or Class-Aware Sampling."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "training.log")

    epochs = config.get("epochs", 10)
    batch_size = config.get("batch_size", 8)
    lr = config.get("learning_rate", 3e-5)
    weight_decay = config.get("weight_decay", 0.01)
    max_length = config.get("max_length", 256)
    warmup_ratio = config.get("warmup_ratio", 0.1)
    patience = config.get("early_stopping_patience", 2)

    train_ds = WordTokenClassificationDataset(
        train_df, tagger.tokenizer, max_length=max_length, is_iast=getattr(tagger, "is_iast", False)
    )

    if sentence_weights is not None:
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sentence_weights),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    if loss_type == "weighted_ce":
        if class_weights is None:
            raise ValueError("class_weights required for weighted_ce")
        criterion: nn.Module = nn.CrossEntropyLoss(
            weight=class_weights.to(device), ignore_index=-100
        )
    elif loss_type == "focal":
        criterion = TokenFocalLoss(alpha=class_weights, gamma=gamma, ignore_index=-100)
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    tagger.model.to(device)
    optimizer = torch.optim.AdamW(tagger.model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history_records = []
    checkpoint_dir = run_dir / "checkpoint"

    logger.info(f"Training {tagger.model_id} | loss={loss_type} | sampler={'weighted' if sentence_weights else 'standard'} | n_train={len(train_df)}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tagger.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = tagger.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            if loss_type == "ce":
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            elif loss_type == "weighted_ce":
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            else:
                loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(tagger.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        val_preds = tagger.predict_words(
            list(val_df["tokens"]), device=device, batch_size=batch_size, max_length=max_length
        )
        val_metrics, _, _, _ = evaluate_predictions(val_df, val_preds)
        val_f1 = val_metrics["macro_f1"]
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Loss: {avg_loss:.4f} - "
            f"Val Acc: {val_metrics['accuracy']:.4f} - Val Macro F1: {val_f1:.4f}"
        )
        history_records.append({
            "epoch": epoch, "train_loss": avg_loss,
            "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_f1,
            "val_weighted_f1": val_metrics["weighted_f1"], "duration_seconds": elapsed,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_metrics = val_metrics
            patience_counter = 0
            if save_checkpoint:
                tagger.save(checkpoint_dir, config)
            else:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in tagger.model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    history_df = pd.DataFrame(history_records)
    history_df.to_csv(run_dir / "training_history.csv", index=False)

    if save_checkpoint:
        del tagger, optimizer, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        best_tagger = TransformerTagger.load(checkpoint_dir, device=device)
    else:
        if best_state_dict is not None:
            tagger.model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        best_tagger = tagger

    logger.info(f"Finished. Best epoch: {best_epoch}, Val Macro F1: {best_val_f1:.4f}")
    return best_tagger, best_metrics, history_df


def train_bilstm_crf_balanced(
    model: BiLSTMCRF,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vocabulary: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    loss_type: str = "crf",
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
    sentence_weights: list[float] | None = None,
    save_checkpoint: bool = True,
) -> tuple[BiLSTMCRF, dict[str, Any], pd.DataFrame]:
    """Train BiLSTM-CRF with sequence-level CRF, Weighted-CRF, Focal-CRF, or Class-Aware Sampling."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "training.log")

    epochs = config.get("epochs", 25)
    batch_size = config.get("batch_size", 32)
    lr = config.get("learning_rate", 0.001)
    weight_decay = config.get("weight_decay", 1e-4)
    patience = config.get("early_stopping_patience", 5)

    train_ds = SequenceTaggingDataset(train_df, vocabulary)
    val_ds = SequenceTaggingDataset(val_df, vocabulary)

    if sentence_weights is not None:
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sentence_weights),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_sequences)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history_records = []
    checkpoint_dir = run_dir / "checkpoint"

    if class_weights is not None:
        cw_dev = class_weights.to(device)
    else:
        cw_dev = None

    logger.info(f"Training BiLSTM-CRF | loss={loss_type} | sampler={'weighted' if sentence_weights else 'standard'} | n_train={len(train_df)}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            if loss_type == "crf":
                loss = model(input_ids, mask=mask, tags=labels)
            else:
                emissions = model.emissions(input_ids)
                crf_mask = mask.to(dtype=torch.bool)
                # Per-sentence negative log-likelihood: shape [B]
                sent_nll = -model.crf(emissions, labels, mask=crf_mask, reduction="none")
                seq_lens = crf_mask.sum(dim=1).clamp(min=1).float()
                if loss_type == "weighted_crf" and cw_dev is not None:
                    # Sequence-level inverse-frequency weight: mean token weight per sentence
                    tok_w = cw_dev[labels] * crf_mask.float()
                    sent_w = tok_w.sum(dim=1) / seq_lens
                    loss = (sent_nll * sent_w).mean() / seq_lens.mean()
                elif loss_type == "focal_crf":
                    # Sequence-level focal modulation based on per-token normalized seq probability
                    p_seq = torch.exp(-(sent_nll.detach() / seq_lens)).clamp(min=1e-6, max=1.0 - 1e-6)
                    focal_w = (1.0 - p_seq).pow(gamma)
                    if cw_dev is not None:
                        tok_w = cw_dev[labels] * crf_mask.float()
                        sent_w = tok_w.sum(dim=1) / seq_lens
                        focal_w = focal_w * sent_w
                    loss = (sent_nll * focal_w).mean() / seq_lens.mean()
                else:
                    loss = sent_nll.mean() / seq_lens.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        val_preds = decode_bilstm_predictions(model, val_loader, device)
        val_metrics, _, _, _ = evaluate_predictions(val_df, val_preds)
        val_f1 = val_metrics["macro_f1"]
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Loss: {avg_loss:.4f} - "
            f"Val Acc: {val_metrics['accuracy']:.4f} - Val Macro F1: {val_f1:.4f}"
        )
        history_records.append({
            "epoch": epoch, "train_loss": avg_loss,
            "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_f1,
            "val_weighted_f1": val_metrics["weighted_f1"], "duration_seconds": elapsed,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_metrics = val_metrics
            patience_counter = 0
            if save_checkpoint:
                model.save(checkpoint_dir / "model.pt", vocabulary, config)
            else:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    history_df = pd.DataFrame(history_records)
    history_df.to_csv(run_dir / "training_history.csv", index=False)

    if save_checkpoint:
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        best_model, _, _ = BiLSTMCRF.load(checkpoint_dir / "model.pt", device=device)
    else:
        if best_state_dict is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        best_model = model

    logger.info(f"Finished. Best epoch: {best_epoch}, Val Macro F1: {best_val_f1:.4f}")
    return best_model, best_metrics, history_df


# ---------------------------------------------------------------------------
# Objective 5 Accuracy Optimization: New Weighting & Controlled Trainers
# ---------------------------------------------------------------------------
from collections import Counter


def compute_capped_class_weights(
    train_df: pd.DataFrame,
    tag_inventory: list[str],
    max_cap: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute normalized inverse-frequency class weights with a strict maximum cap."""
    counts = Counter(t for tags in train_df["tags"] for t in tags)
    total = sum(counts.values())
    active_tags = [t for t in tag_inventory if counts.get(t, 0) > 0]
    n_active = max(len(active_tags), 1)

    raw_weights = {}
    for t in tag_inventory:
        c = counts.get(t, 0)
        if c > 0:
            raw_weights[t] = min(total / (n_active * c), max_cap)
        else:
            raw_weights[t] = 1.0

    # Normalize active weights to mean 1.0, then enforce strict max_cap
    active_mean = float(np.mean([raw_weights[t] for t in active_tags])) if active_tags else 1.0
    norm_weights = {}
    for t in tag_inventory:
        if counts.get(t, 0) > 0:
            norm_weights[t] = min(raw_weights[t] / max(active_mean, 1e-8), max_cap)
        else:
            norm_weights[t] = 1.0

    tensor_w = torch.tensor([norm_weights[t] for t in tag_inventory], dtype=torch.float32)
    return tensor_w, norm_weights


def compute_effective_number_weights(
    train_df: pd.DataFrame,
    tag_inventory: list[str],
    beta: float = 0.99,
    max_cap: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Effective-Number class weights: w_c proportional to (1 - beta) / (1 - beta^n_c)."""
    counts = Counter(t for tags in train_df["tags"] for t in tags)
    active_tags = [t for t in tag_inventory if counts.get(t, 0) > 0]

    raw_weights = {}
    for t in tag_inventory:
        n_c = counts.get(t, 0)
        if n_c > 0:
            eff_num = (1.0 - (beta ** n_c)) / max(1.0 - beta, 1e-12)
            raw_weights[t] = 1.0 / max(eff_num, 1e-12)
        else:
            raw_weights[t] = 1.0

    active_mean = float(np.mean([raw_weights[t] for t in active_tags])) if active_tags else 1.0
    norm_weights = {}
    for t in tag_inventory:
        if counts.get(t, 0) > 0:
            w = raw_weights[t] / max(active_mean, 1e-8)
            if max_cap is not None:
                w = min(w, max_cap)
            norm_weights[t] = float(w)
        else:
            norm_weights[t] = 1.0

    tensor_w = torch.tensor([norm_weights[t] for t in tag_inventory], dtype=torch.float32)
    return tensor_w, norm_weights


def train_transformer_opt(
    tagger: TransformerTagger,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    loss_type: str = "ce",
    class_weights: torch.Tensor | None = None,
    gamma: float = 1.0,
    scheduler_type: str = "linear",
    label_smoothing: float = 0.0,
    max_grad_norm: float = 1.0,
    selection_metric: str = "accuracy",
    save_checkpoint: bool = True,
) -> tuple[TransformerTagger, dict[str, Any], pd.DataFrame]:
    """Train TransformerTagger with controlled LR, scheduler, label smoothing, and News-val selection."""
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "training.log")

    epochs = config.get("epochs", 10)
    batch_size = config.get("batch_size", 8)
    lr = config.get("learning_rate", 3e-5)
    weight_decay = config.get("weight_decay", 0.01)
    max_length = config.get("max_length", 256)
    warmup_ratio = config.get("warmup_ratio", 0.1)
    patience = config.get("early_stopping_patience", 2)

    train_ds = WordTokenClassificationDataset(
        train_df,
        tagger.tokenizer,
        max_length=max_length,
        is_iast=getattr(tagger, "is_iast", False),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    tagger.model.to(device)
    optimizer = torch.optim.AdamW(tagger.model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    if scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    if loss_type in ("weighted_ce", "capped_ce", "effective_ce") and class_weights is not None:
        loss_fn: nn.Module = nn.CrossEntropyLoss(weight=class_weights.to(device), ignore_index=-100, label_smoothing=label_smoothing)
    elif loss_type in ("focal", "cb_focal"):
        alpha = class_weights.to(device) if class_weights is not None else None
        loss_fn = TokenFocalLoss(alpha=alpha, gamma=gamma, ignore_index=-100)
    else:
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=label_smoothing)

    best_score = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history_records = []
    checkpoint_dir = run_dir / "checkpoint"

    logger.info(
        f"Training {tagger.model_id} | loss={loss_type} | lr={lr} | sched={scheduler_type} "
        f"| wd={weight_decay} | ls={label_smoothing} | sel={selection_metric} | n_train={len(train_df)}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tagger.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = tagger.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tagger.model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        val_preds = tagger.predict_words(list(val_df["tokens"]), device=device, batch_size=batch_size, max_length=max_length)
        val_metrics, _, _, _ = evaluate_predictions(val_df, val_preds)
        cur_score = val_metrics[selection_metric]
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Loss: {avg_loss:.4f} - "
            f"Val Acc: {val_metrics['accuracy']:.4f} - Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )
        history_records.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "duration_seconds": elapsed,
        })

        if cur_score > best_score:
            best_score = cur_score
            best_epoch = epoch
            best_metrics = val_metrics
            patience_counter = 0
            if save_checkpoint:
                tagger.save(checkpoint_dir, config)
            else:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in tagger.model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    history_df = pd.DataFrame(history_records)
    history_df.to_csv(run_dir / "training_history.csv", index=False)

    if save_checkpoint:
        del tagger, optimizer, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        best_tagger = TransformerTagger.load(checkpoint_dir, device=device)
    else:
        if best_state_dict is not None:
            tagger.model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        best_tagger = tagger

    logger.info(f"Finished. Best epoch: {best_epoch}, Best {selection_metric}: {best_score:.4f}")
    return best_tagger, best_metrics, history_df


def train_bilstm_crf_opt(
    model: BiLSTMCRF,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vocabulary: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    config: dict[str, Any],
    loss_type: str = "crf",
    class_weights: torch.Tensor | None = None,
    gamma: float = 1.0,
    scheduler_type: str = "none",
    max_grad_norm: float = 5.0,
    selection_metric: str = "accuracy",
    save_checkpoint: bool = True,
) -> tuple[BiLSTMCRF, dict[str, Any], pd.DataFrame]:
    """Train BiLSTM-CRF with sequence-level CRF, Capped/Effective Weighted-CRF, or CB-Focal-CRF."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "training.log")

    epochs = config.get("epochs", 25)
    batch_size = config.get("batch_size", 32)
    lr = config.get("learning_rate", 0.001)
    weight_decay = config.get("weight_decay", 1e-4)
    patience = config.get("early_stopping_patience", 5)

    train_ds = SequenceTaggingDataset(train_df, vocabulary)
    val_ds = SequenceTaggingDataset(val_df, vocabulary)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if scheduler_type == "cosine"
        else None
    )

    best_score = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history_records = []
    checkpoint_dir = run_dir / "checkpoint"
    cw_dev = class_weights.to(device) if class_weights is not None else None

    logger.info(
        f"Training BiLSTM-CRF | loss={loss_type} | lr={lr} | sched={scheduler_type} "
        f"| wd={weight_decay} | sel={selection_metric} | n_train={len(train_df)}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            if loss_type == "crf":
                loss = model(input_ids, mask=mask, tags=labels)
            else:
                emissions = model.emissions(input_ids)
                crf_mask = mask.to(dtype=torch.bool)
                sent_nll = -model.crf(emissions, labels, mask=crf_mask, reduction="none")
                seq_lens = crf_mask.sum(dim=1).clamp(min=1).float()

                if loss_type in ("weighted_crf", "capped_crf", "effective_crf") and cw_dev is not None:
                    tok_w = cw_dev[labels] * crf_mask.float()
                    sent_w = tok_w.sum(dim=1) / seq_lens
                    loss = (sent_nll * sent_w).mean() / seq_lens.mean()
                elif loss_type in ("focal_crf", "cb_focal_crf"):
                    p_seq = torch.exp(-(sent_nll.detach() / seq_lens)).clamp(min=1e-6, max=1.0 - 1e-6)
                    focal_w = (1.0 - p_seq).pow(gamma)
                    if cw_dev is not None:
                        tok_w = cw_dev[labels] * crf_mask.float()
                        sent_w = tok_w.sum(dim=1) / seq_lens
                        focal_w = focal_w * sent_w
                    loss = (sent_nll * focal_w).mean() / seq_lens.mean()
                else:
                    loss = sent_nll.mean() / seq_lens.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        if scheduler is not None:
            scheduler.step()

        avg_loss = total_loss / max(num_batches, 1)
        val_preds = decode_bilstm_predictions(model, val_loader, device)
        val_metrics, _, _, _ = evaluate_predictions(val_df, val_preds)
        cur_score = val_metrics[selection_metric]
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Loss: {avg_loss:.4f} - "
            f"Val Acc: {val_metrics['accuracy']:.4f} - Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )
        history_records.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "duration_seconds": elapsed,
        })

        if cur_score > best_score:
            best_score = cur_score
            best_epoch = epoch
            best_metrics = val_metrics
            patience_counter = 0
            if save_checkpoint:
                model.save(checkpoint_dir / "model.pt", vocabulary, config)
            else:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    history_df = pd.DataFrame(history_records)
    history_df.to_csv(run_dir / "training_history.csv", index=False)

    if save_checkpoint:
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        best_model, _, _ = BiLSTMCRF.load(checkpoint_dir / "model.pt", device=device)
    else:
        if best_state_dict is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        best_model = model

    logger.info(f"Finished. Best epoch: {best_epoch}, Best {selection_metric}: {best_score:.4f}")
    return best_model, best_metrics, history_df
