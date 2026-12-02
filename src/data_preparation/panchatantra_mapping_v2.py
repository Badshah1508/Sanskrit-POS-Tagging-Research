"""Versioned Panchatantra-to-News POS Tag Mapping (v2 — Option A Occurrence-Level Contextual Mapping).

Preserves raw data and v1 outputs untouched. Rebuilds processed Panchatantra datasets
into outputs/Panchatantra_output/datasets_v2/ and saves audit/validation reports
under outputs/Panchatantra_output/MAPPING_AUDIT/.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_preparation.dataset import TARGET_TAGS, validate_split_frame

# ---------------------------------------------------------------------------
# Versioned Mapping Rules (v2)
# ---------------------------------------------------------------------------
BASE_TAG_MAP_V2: dict[str, str] = {
    "NP": "N",
    "NS": "NS",
    "NV": "A",
    "KN": "NV",
    "KKS": "NV",
    "KNV": "NV",     # Corrected: 277 participial adjectives -> NV (1 exception बलवन्तः -> KNV)
    "KP": "KP",
    "SN": "SN",
    "SSN": "SN",
    "SNV": "SNV",
    "PUNC": "PU",
    "A": "AVN",      # Default for general particles (contextual overrides below for AVP/SAMB/K)
    "AN": "AVN",
    "INTF": "AVN",
    "AUD": "AVN",
    "ASD": "AVN",
    "AP": "AVN",     # Default for interrogative indeclinables (overrides below for SN/SNV/N)
    "APY": "SAMB",   # Corrected: coordinating conjunctions -> SAMB (except अपि -> AVN)
    "AVK": "SAMB",   # Corrected: clausal conjunctions -> SAMB (contextual overrides -> AVP)
    "AUP": "K",      # Corrected: postpositions -> K (contextual overrides -> AVP/AVUP/N)
    "ABS": "AVU",
    "ASMB": "AVU",
    "KV": "AVP",
    "DV": "DVI",
    "SMK": "AVC",
    "SMKY": "AVC",
    "SMKP": "A",
}

AUP_AVP_WORDS = {"समीपम्", "सहसा", "दूरतः", "दूरात्", "सर्वतः", "पुरतः"}
AVK_AVP_WORDS = {"तत्र", "यत्र", "अत्र", "पश्चात्"}
A_AVP_WORDS = {
    "तत्र", "अत्र", "कदाचित्", "पुनः", "अद्य", "भूयः", "यत्र", "अन्तरे",
    "तदा", "इह", "सर्वत्र", "सर्वदा", "सदा", "अधुना", "इदानीम्", "कदा",
    "एकदा", "अन्यत्र", "उपरि", "अधः", "बहिः", "पुरः", "अग्रतः", "पश्चात्",
}
A_SAMB_WORDS = {
    "अथ", "यदि", "च", "वा", "अथवा", "यतः", "अतः", "यत्", "तु",
    "चेत्", "किन्तु", "यद्यपि", "तथापि", "तस्मात्", "परम्",
}
AP_PRON_SN = {"कः", "को", "का", "किञ्चित्"}
AP_PRON_SNV = {"कस्मिन्", "कस्मिंश्चित्", "कियता", "कीदृक्", "कीदृशः"}


def clean_and_map_panchatantra(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply v2 occurrence-level contextual mapping and clean upstream slash artifacts."""
    # Exclude sentences containing NaN or UA tags without fabricating labels
    excluded_sids = set(raw_df[raw_df["tag"].isna() | (raw_df["tag"] == "UA")]["sentence_id"])
    excluded_df = raw_df[raw_df["sentence_id"].isin(excluded_sids)].copy()

    clean_raw = raw_df[~raw_df["sentence_id"].isin(excluded_sids)].copy()

    # Precompute sentence-level presence of यावत् for AVK तावत्/तावद् correlative check
    sids_with_yavat = set(
        clean_raw[clean_raw["word"].astype(str) == "यावत्"]["sentence_id"]
    )

    mapped_rows = []
    slash_resolutions = []

    for r in clean_raw.itertuples():
        sid = int(r.sentence_id)
        wnum = int(r.word_number)
        w = str(r.word)
        src_tag = str(r.tag)
        sent = str(r.sentence)

        # 1. Handle upstream slash artifacts cleanly
        if "/" in w:
            m_punc_comma = re.match(r"^(.+)/([A-Z]+),$", w)
            m_punc_danda = re.match(r"^(.+)।/([A-Z]+)$", w)
            m_embedded = re.match(r"^(.+)/([A-Z]+)$", w)

            if src_tag == "PUNC" and m_punc_comma:
                base_w, emb_tag = m_punc_comma.group(1), m_punc_comma.group(2)
                tgt1 = BASE_TAG_MAP_V2.get(emb_tag, "N")
                mapped_rows.append({"sentence_id": sid, "word_number": wnum, "word": base_w, "source_tag": emb_tag, "target_tag": tgt1, "mapping_rule": f"slash_split_word({w})", "sentence": sent})
                mapped_rows.append({"sentence_id": sid, "word_number": wnum + 0.5, "word": ",", "source_tag": "PUNC", "target_tag": "PU", "mapping_rule": f"slash_split_comma({w})", "sentence": sent})
                slash_resolutions.append({"sentence_id": sid, "raw_word": w, "raw_tag": src_tag, "action": f"split -> {base_w}({tgt1}) + ,(PU)"})
                continue
            elif src_tag == "PUNC" and m_punc_danda:
                base_w, emb_tag = m_punc_danda.group(1), m_punc_danda.group(2)
                tgt1 = BASE_TAG_MAP_V2.get(emb_tag, "N")
                mapped_rows.append({"sentence_id": sid, "word_number": wnum, "word": base_w, "source_tag": emb_tag, "target_tag": tgt1, "mapping_rule": f"slash_split_word({w})", "sentence": sent})
                mapped_rows.append({"sentence_id": sid, "word_number": wnum + 0.5, "word": "।", "source_tag": "PUNC", "target_tag": "PU", "mapping_rule": f"slash_split_danda({w})", "sentence": sent})
                slash_resolutions.append({"sentence_id": sid, "raw_word": w, "raw_tag": src_tag, "action": f"split -> {base_w}({tgt1}) + ।(PU)"})
                continue
            elif w == "॥/PUNC" and src_tag == "PUNC":
                w = "॥"
                slash_resolutions.append({"sentence_id": sid, "raw_word": r.word, "raw_tag": src_tag, "action": "strip -> ॥(PU)"})
            elif w.endswith("/"):
                w = w[:-1]
                slash_resolutions.append({"sentence_id": sid, "raw_word": r.word, "raw_tag": src_tag, "action": f"strip_trailing_slash -> {w}"})
            elif m_embedded:
                w = m_embedded.group(1)
                slash_resolutions.append({"sentence_id": sid, "raw_word": r.word, "raw_tag": src_tag, "action": f"strip_embedded_tag -> {w}({src_tag})"})

        # 2. Occurrence-level contextual mapping
        rule = "direct_v2"
        if src_tag == "KNV":
            if w == "बलवन्तः" and sid == 2648:
                tgt, rule = "KNV", "knv_taddhita_exception"
            else:
                tgt, rule = "NV", "knv_participle_to_nv"

        elif src_tag == "AUP":
            if sid == 3205 and w == "प्रति":
                tgt, rule = "AVUP", "aup_praty_aham_to_avup"
            elif sid == 2550 and w == "अन्तरम्":
                tgt, rule = "N", "aup_antaram_noun_to_n"
            elif sid == 444 and w == "समम्":
                tgt, rule = "AVP", "aup_samam_adverb_to_avp"
            elif w in AUP_AVP_WORDS:
                tgt, rule = "AVP", "aup_adverb_to_avp"
            else:
                tgt, rule = "K", "aup_postposition_to_k"

        elif src_tag == "AVK":
            if w in AVK_AVP_WORDS:
                tgt, rule = "AVP", "avk_adverb_to_avp"
            elif w == "ततः":
                if wnum == 1:
                    tgt, rule = "SAMB", "avk_tatah_initial_connector_to_samb"
                else:
                    tgt, rule = "AVP", "avk_tatah_noninitial_adverb_to_avp"
            elif w == "अथ":
                tgt, rule = "SAMB", "avk_atha_discourse_connector_to_samb"
            elif w == "यावत्":
                tgt, rule = "SAMB", "avk_yavat_correlative_to_samb"
            elif w in {"तावत्", "तावद्"}:
                if sid in sids_with_yavat:
                    tgt, rule = "SAMB", "avk_tavat_correlative_to_samb"
                else:
                    tgt, rule = "AVP", "avk_tavat_standalone_adverb_to_avp"
            else:
                tgt, rule = "SAMB", "avk_conjunction_to_samb"

        elif src_tag == "APY":
            if w == "अपि":
                tgt, rule = "AVN", "apy_api_particle_to_avn"
            else:
                tgt, rule = "SAMB", "apy_conjunction_to_samb"

        elif src_tag == "AP":
            if w == "पाशम्":
                tgt, rule = "N", "ap_pasham_noun_error_fix"
            elif w in AP_PRON_SN:
                tgt, rule = "SN", "ap_interrogative_pronoun_to_sn"
            elif w in AP_PRON_SNV:
                tgt, rule = "SNV", "ap_interrogative_det_to_snv"
            else:
                tgt, rule = "AVN", "ap_interrogative_indeclinable_to_avn"

        elif src_tag == "A":
            if w == "सह":
                tgt, rule = "K", "a_saha_postposition_to_k"
            elif w in A_SAMB_WORDS:
                tgt, rule = "SAMB", "a_conjunction_to_samb"
            elif w in A_AVP_WORDS:
                tgt, rule = "AVP", "a_adverb_to_avp"
            else:
                tgt, rule = "AVN", "a_particle_to_avn"

        else:
            tgt = BASE_TAG_MAP_V2[src_tag]

        assert tgt in TARGET_TAGS, f"Invalid target tag {tgt} for {w}/{src_tag}"
        mapped_rows.append({
            "sentence_id": sid, "word_number": wnum, "word": w,
            "source_tag": src_tag, "target_tag": tgt, "mapping_rule": rule, "sentence": sent,
        })

    mapped_df = pd.DataFrame(mapped_rows).sort_values(["sentence_id", "word_number"]).reset_index(drop=True)
    meta = {
        "raw_tokens": int(len(raw_df)),
        "raw_sentences": int(raw_df["sentence_id"].nunique()),
        "excluded_sentences": int(len(excluded_sids)),
        "excluded_tokens": int(len(excluded_df)),
        "mapped_tokens_v2": int(len(mapped_df)),
        "mapped_sentences_v2": int(mapped_df["sentence_id"].nunique()),
        "slash_artifacts_resolved": int(len(slash_resolutions)),
    }
    return mapped_df, pd.DataFrame(slash_resolutions), meta


def rebuild_v2_splits(root: Path) -> None:
    """Rebuild Panchatantra v2 datasets preserving exact v1 train/val/test sentence_ids."""
    raw_df = pd.read_csv(root / "data" / "raw" / "Panchatantra_clean.csv")
    mapped_df, slash_df, meta = clean_and_map_panchatantra(raw_df)

    v1_ds_dir = root / "outputs" / "Panchatantra_output" / "datasets"
    v2_ds_dir = root / "outputs" / "Panchatantra_output" / "datasets_v2"
    audit_dir = root / "outputs" / "Panchatantra_output" / "MAPPING_AUDIT"
    v2_ds_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Save corrected full token-level dataset & slash resolution log
    mapped_df.to_csv(audit_dir / "CORRECTED_PANCHATANTRA_DATASET.csv", index=False)
    slash_df.to_csv(audit_dir / "SLASH_ARTIFACT_RESOLUTIONS.csv", index=False)

    # Group by sentence_id
    sent_df = (
        mapped_df.groupby("sentence_id", sort=False)
        .agg({"word": list, "target_tag": list, "source_tag": list})
        .reset_index()
        .rename(columns={"word": "tokens", "target_tag": "tags", "source_tag": "source_tags"})
    )
    sent_df["doc_id"] = sent_df["sentence_id"]

    # Preserve exact v1 sentence_id assignments
    split_sids = {}
    for sname in ["panchatantra_train", "panchatantra_validation", "panchatantra_test"]:
        v1_s = pd.DataFrame(json.loads((v1_ds_dir / f"{sname}.json").read_text(encoding="utf-8")))
        sids = set(v1_s["sentence_id"].tolist())
        sub = sent_df[sent_df["sentence_id"].isin(sids)].reset_index(drop=True)
        validate_split_frame(sub, f"{sname}_v2")
        sub[["doc_id", "sentence_id", "tokens", "tags"]].to_json(
            v2_ds_dir / f"{sname}.json", orient="records", force_ascii=False, indent=2
        )
        # Also token-level CSV
        t_rows = []
        for r in sub.itertuples():
            for idx, (tok, tag) in enumerate(zip(r.tokens, r.tags), 1):
                t_rows.append({"doc_id": r.doc_id, "sentence_id": r.sentence_id, "token_id": idx, "token": tok, "tag": tag})
        pd.DataFrame(t_rows).to_csv(v2_ds_dir / f"{sname}.csv", index=False)
        split_sids[sname] = (len(sub), sum(len(t) for t in sub["tokens"]))

    # Recalculate panchatantra_train v2 tag frequencies and tiers
    tr_v2 = pd.DataFrame(json.loads((v2_ds_dir / "panchatantra_train.json").read_text(encoding="utf-8")))
    c_tr_v2 = pd.Series([t for ts in tr_v2["tags"] for t in ts]).value_counts().reindex(TARGET_TAGS, fill_value=0)
    tiers_v2 = {
        "frequent": [t for t in TARGET_TAGS if c_tr_v2[t] >= 1000],
        "medium": [t for t in TARGET_TAGS if 200 <= c_tr_v2[t] < 1000],
        "rare_active": [t for t in TARGET_TAGS if 0 < c_tr_v2[t] < 200],
        "absent": [t for t in TARGET_TAGS if c_tr_v2[t] == 0],
        "counts": {t: int(c_tr_v2[t]) for t in TARGET_TAGS},
    }
    (v2_ds_dir / "split_manifest_v2.json").write_text(
        json.dumps({"meta": meta, "splits": split_sids, "train_tiers_v2": tiers_v2}, indent=2),
        encoding="utf-8",
    )
    print("v2 Datasets Rebuilt Successfully!")
    print("Meta:", meta)
    print("Splits:", split_sids)
    print("Train Tiers v2:", {k: v for k, v in tiers_v2.items() if k != "counts"})


if __name__ == "__main__":
    rebuild_v2_splits(Path("/home/siba/P25DS023/Cross-Domain-23"))
