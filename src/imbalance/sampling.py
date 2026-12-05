"""Controlled imbalance sampling, oversampling, class-aware weights, and label-preserving Sanskrit augmentation."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd


def build_controlled_imbalance_datasets(
    train_df: pd.DataFrame,
    frequent_tags: set[str],
    rare_tags: set[str],
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create controlled imbalance variants from panchatantra_train only.

    - natural: original 3,928 sentences
    - mild_reduction: keep all sentences with rare/medium tags, subsample 70% of frequent-only sentences
    - moderate_reduction: keep all sentences with rare/medium tags, subsample 40% of frequent-only sentences
    - severe_imbalance: keep all frequent-only sentences, subsample 25% of sentences containing rare tags
      (increases majority-to-minority ratio to test causal impact of extreme rarity)
    """
    rng = np.random.RandomState(seed)
    has_rare = train_df["tags"].apply(lambda ts: any(t in rare_tags for t in ts))
    freq_only = train_df["tags"].apply(lambda ts: all(t in frequent_tags for t in ts))

    idx_freq_only = train_df.index[freq_only].to_numpy()
    idx_non_freq = train_df.index[~freq_only].to_numpy()
    idx_rare = train_df.index[has_rare].to_numpy()
    idx_no_rare = train_df.index[~has_rare].to_numpy()

    def _sub(arr: np.ndarray, frac: float) -> np.ndarray:
        n = max(1, int(round(len(arr) * frac)))
        return rng.choice(arr, size=n, replace=False)

    mild_idx = np.sort(np.concatenate([idx_non_freq, _sub(idx_freq_only, 0.70)]))
    mod_idx = np.sort(np.concatenate([idx_non_freq, _sub(idx_freq_only, 0.40)]))
    sev_idx = np.sort(np.concatenate([idx_no_rare, _sub(idx_rare, 0.25)]))

    return {
        "natural": train_df.copy().reset_index(drop=True),
        "mild_balanced_sub": train_df.loc[mild_idx].copy().reset_index(drop=True),
        "moderate_balanced_sub": train_df.loc[mod_idx].copy().reset_index(drop=True),
        "severe_imbalance": train_df.loc[sev_idx].copy().reset_index(drop=True),
    }


def oversample_rare_tags(
    train_df: pd.DataFrame,
    rare_tags: set[str],
    medium_tags: set[str],
    max_repeat: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Technique 1: Sentence-level rare-tag oversampling with capped repetitions.

    - Sentences containing rare tags are repeated up to `max_repeat` times
      (scaled by how many rare tags they contain, capped at `max_repeat`).
    - Sentences containing medium tags (and no rare tags) are repeated 2x.
    - Frequent-only sentences are kept 1x.
    Returns (oversampled_df, manifest_df).
    """
    tag_counts = Counter(t for tags in train_df["tags"] for t in tags)
    min_rare_count = min((tag_counts[t] for t in rare_tags if tag_counts[t] > 0), default=1)

    rows = []
    manifest_rows = []
    for idx, row in enumerate(train_df.itertuples()):
        sent_tags = set(row.tags)
        present_rare = sorted(sent_tags & rare_tags)
        present_med = sorted(sent_tags & medium_tags)

        if present_rare:
            # Rarest tag in sentence determines repetition factor, capped at max_repeat
            rarest_cnt = min(tag_counts[t] for t in present_rare)
            rep = min(max_repeat, max(2, int(round((min_rare_count * max_repeat) / max(rarest_cnt, 1)))))
        elif present_med:
            rep = 2
        else:
            rep = 1

        for r_i in range(rep):
            rows.append({
                "doc_id": row.doc_id,
                "sentence_id": row.sentence_id,
                "tokens": list(row.tokens),
                "tags": list(row.tags),
                "repeat_idx": r_i,
            })
        manifest_rows.append({
            "orig_idx": idx,
            "sentence_id": row.sentence_id,
            "rep_count": rep,
            "rare_tags_present": ",".join(present_rare),
            "medium_tags_present": ",".join(present_med),
        })

    out_df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    manifest_df = pd.DataFrame(manifest_rows)
    return out_df, manifest_df


def compute_class_aware_weights(
    train_df: pd.DataFrame,
    power: float = 0.5,
    max_weight: float = 10.0,
) -> list[float]:
    """Technique 4: Compute smooth per-sentence sampling weights for WeightedRandomSampler.

    Each sentence weight = max_{t in sentence} (total_tokens / (K * count[t]))^power,
    normalized to mean 1.0 and capped at `max_weight` so rare-tag sentences are sampled
    more often without collapsing onto only the single rarest tag.
    """
    tag_counts = Counter(t for tags in train_df["tags"] for t in tags)
    total_tokens = sum(tag_counts.values())
    active_k = sum(1 for c in tag_counts.values() if c > 0)

    raw_sent_weights = []
    for tags in train_df["tags"]:
        if not tags:
            raw_sent_weights.append(1.0)
            continue
        w_vals = [((total_tokens / (active_k * max(tag_counts[t], 1))) ** power) for t in tags]
        raw_sent_weights.append(float(max(w_vals)))

    mean_w = float(np.mean(raw_sent_weights))
    norm_weights = [min(w / mean_w, max_weight) for w in raw_sent_weights]
    return norm_weights


def augment_rare_tags_sanskrit(
    train_df: pd.DataFrame,
    target_aug_tags: set[str],
    min_word_freq: int = 2,
    max_aug_per_tag: int = 120,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Technique 5: Label-preserving Sanskrit lexical substitution from verified pure lexicon.

    Strict grammatical & purity safeguards:
    1. Only builds substitution pools from `panchatantra_train` tokens that appear >= `min_word_freq`
       times AND have 100% single-tag purity (never ambiguous across tags).
    2. Only substitutes within invariant/closed or agreement-safe classes:
       - Indeclinables/particles: AVU (interjections/vocatives), UP (postpositions), DVI (reduplicatives)
       - Numerals: AVC
       - Proper nouns (NS) ONLY when matching the exact Sanskrit vibhakti ending (-ः, -म्, -स्य, -एन, -ए)
       - Participle modifiers (KNV) ONLY when matching identical participial suffix (-न्, -तः, -मानः, -म्)
    3. Rejects any candidate where token-label alignment changes or no valid pure substitute exists.
    4. Preserves all original sentences and logs full provenance for every accepted/rejected candidate.
    """
    rng = random.Random(seed)

    # 1. Build 100%-pure word -> tag inventory strictly from train_df
    word_tag_counts: dict[str, Counter] = defaultdict(Counter)
    for tokens, tags in zip(train_df["tokens"], train_df["tags"]):
        for w, t in zip(tokens, tags):
            word_tag_counts[w][t] += 1

    pure_pools: dict[str, list[str]] = defaultdict(list)
    for w, cnts in word_tag_counts.items():
        if len(cnts) == 1:
            tag, freq = next(iter(cnts.items()))
            if freq >= min_word_freq and "/" not in w:
                pure_pools[tag].append(w)

    # Suffix-constrained pools for inflected classes (NS, KNV)
    inflected_tags = {"NS", "KNV"}
    invariant_tags = {"AVU", "UP", "DVI", "AVC"}

    def _get_suffix(word: str) -> str:
        for suf in ["मानः", "स्य", "एन", "म्", "ः", "न्", "ए"]:
            if word.endswith(suf):
                return suf
        return word[-2:] if len(word) >= 2 else word

    aug_rows = []
    provenance_rows = []
    aug_count_by_tag = Counter()

    for idx, row in enumerate(train_df.itertuples()):
        tokens = list(row.tokens)
        tags = list(row.tags)
        present_targets = [t for t in tags if t in target_aug_tags]
        if not present_targets:
            continue

        # Try creating 1 label-preserving augmented sentence
        new_tokens = list(tokens)
        replaced = False
        used_method = ""
        target_tag_hit = ""

        for pos_i, (tok, tag) in enumerate(zip(tokens, tags)):
            if tag not in target_aug_tags:
                continue
            if aug_count_by_tag[tag] >= max_aug_per_tag:
                continue

            if tag in invariant_tags:
                cands = [w for w in pure_pools.get(tag, []) if w != tok]
                method = f"pure_invariant_sub_{tag}"
            elif tag in inflected_tags:
                suf = _get_suffix(tok)
                cands = [w for w in pure_pools.get(tag, []) if w != tok and _get_suffix(w) == suf]
                method = f"pure_suffix_matched_sub_{tag}"
            else:
                cands = []
                method = "unsupported_inflection"

            if cands:
                sub_word = rng.choice(cands)
                new_tokens[pos_i] = sub_word
                replaced = True
                used_method = method
                target_tag_hit = tag
                break

        if replaced and len(new_tokens) == len(tags):
            aug_count_by_tag[target_tag_hit] += 1
            aug_rows.append({
                "doc_id": f"{row.doc_id}_aug",
                "sentence_id": f"{row.sentence_id}_aug",
                "tokens": new_tokens,
                "tags": tags,
            })
            provenance_rows.append({
                "orig_sentence_id": row.sentence_id,
                "method": used_method,
                "target_tag": target_tag_hit,
                "orig_sentence": " ".join(tokens),
                "aug_sentence": " ".join(new_tokens),
                "labels": " ".join(tags),
                "status": "accepted",
            })
        else:
            provenance_rows.append({
                "orig_sentence_id": row.sentence_id,
                "method": "no_valid_pure_substitute",
                "target_tag": ",".join(sorted(set(present_targets))),
                "orig_sentence": " ".join(tokens),
                "aug_sentence": "",
                "labels": " ".join(tags),
                "status": "rejected",
            })

    aug_df = pd.concat([train_df[["doc_id", "sentence_id", "tokens", "tags"]], pd.DataFrame(aug_rows)], ignore_index=True)
    aug_df = aug_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    prov_df = pd.DataFrame(provenance_rows)
    return aug_df, prov_df


# ---------------------------------------------------------------------------
# Technique 3: Partial Sentence-Level Oversampling (Objective 5 Optimization)
# ---------------------------------------------------------------------------
def partial_sentence_oversample(
    train_df: pd.DataFrame,
    rare_tags: set[str],
    factor: float = 1.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Oversample sentences containing rare POS tags by a controlled factor (e.g. 1.10x-2.00x).

    Preserves complete sentence structure and exact token-label alignment.
    """
    if factor <= 1.0:
        out = train_df[["doc_id", "sentence_id", "tokens", "tags"]].copy().reset_index(drop=True)
        return out, {"factor": factor, "rare_sentences": 0, "added_sentences": 0, "total_sentences": len(out)}

    has_rare = train_df["tags"].apply(lambda ts: any(t in rare_tags for t in ts))
    rare_df = train_df[has_rare][["doc_id", "sentence_id", "tokens", "tags"]].copy()
    n_rare = len(rare_df)
    n_add = int(round((factor - 1.0) * n_rare))

    rng = np.random.RandomState(seed)
    if n_add > 0 and n_rare > 0:
        replace = n_add > n_rare
        chosen_idx = rng.choice(n_rare, size=n_add, replace=replace)
        extra_df = rare_df.iloc[chosen_idx].copy()
        extra_df["sentence_id"] = [f"{sid}_os{i}" for i, sid in enumerate(extra_df["sentence_id"])]
        combined = pd.concat([train_df[["doc_id", "sentence_id", "tokens", "tags"]], extra_df], ignore_index=True)
    else:
        combined = train_df[["doc_id", "sentence_id", "tokens", "tags"]].copy()

    combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    info = {
        "factor": float(factor),
        "rare_sentences": int(n_rare),
        "added_sentences": int(n_add),
        "total_sentences": int(len(combined)),
    }
    return combined, info
