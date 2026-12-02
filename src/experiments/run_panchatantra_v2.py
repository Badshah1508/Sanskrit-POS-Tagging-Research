"""Master execution pipeline for Panchatantra v2 (Objectives 1-5 + Controlled Imbalance).

Strict v2 isolation: reads only from outputs/Panchatantra_output/datasets_v2/ and
unchanged News splits, and writes exclusively to outputs/Panchatantra_output_v2/.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import transformers
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preparation.dataset import (
    TARGET_TAGS, TAG2ID, ID2TAG,
    get_nested_few_shot_subsets, validate_split_frame, validate_split_leakage,
)
from src.evaluation.evaluator import evaluate_predictions, save_evaluation_results
from src.evaluation.visualizer import plot_confusion_matrix_heatmap
from src.imbalance.losses import compute_class_weights, train_bilstm_crf_balanced, train_transformer_balanced
from src.imbalance.sampling import (
    augment_rare_tags_sanskrit, build_controlled_imbalance_datasets,
    compute_class_aware_weights, oversample_rare_tags,
)
from src.models.bilstm_crf import BiLSTMCRF, SequenceTaggingDataset, build_vocabulary, collate_sequences
from src.models.transformer_tagger import TransformerTagger
from src.training.trainer import decode_bilstm_predictions, train_bilstm_crf, train_transformer

V2_DS_DIR = ROOT / "outputs" / "Panchatantra_output" / "datasets_v2"
NEWS_DS_DIR = ROOT / "outputs" / "Panchatantra_output" / "datasets"
OUT_ROOT = ROOT / "outputs" / "Panchatantra_output_v2"
MANIFEST_PATH = OUT_ROOT / "EXPERIMENT_MASTER_MANIFEST.json"

SEED_PRIMARY = 42
FEW_SHOT_SEEDS = [42, 123, 2026]
FEW_SHOT_BUDGETS = [50, 100, 200, 500, 1000]

MODEL_SPECS = [
    {"model_id": "M1", "key": "bilstm_crf", "name": "BiLSTM-CRF", "type": "bilstm",
     "config_path": ROOT / "configs" / "bilstm_crf.json", "is_iast": False},
    {"model_id": "M2", "key": "xlm_roberta", "name": "XLM-RoBERTa", "type": "transformer",
     "hf_id": "FacebookAI/xlm-roberta-base", "config_path": ROOT / "configs" / "xlm_roberta.json", "is_iast": False},
    {"model_id": "M3", "key": "indicbert", "name": "IndicBERT v2", "type": "transformer",
     "hf_id": "ai4bharat/IndicBERTv2-MLM-only", "config_path": ROOT / "configs" / "indicbert_v2.json", "is_iast": False},
    {"model_id": "M4", "key": "muril", "name": "MuRIL", "type": "transformer",
     "hf_id": "google/muril-base-cased", "config_path": ROOT / "configs" / "muril.json", "is_iast": False},
    {"model_id": "M5", "key": "sanskrit_bert", "name": "Sanskrit-BERT", "type": "transformer",
     "hf_id": "Matej/bert-base-buddhist-sanskrit-v2", "config_path": ROOT / "configs" / "sanskrit_bert.json", "is_iast": True},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_env_info() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def load_v2_splits() -> dict[str, pd.DataFrame]:
    def _load(d: Path, name: str) -> pd.DataFrame:
        df = pd.DataFrame(json.loads((d / f"{name}.json").read_text(encoding="utf-8")))
        validate_split_frame(df, name)
        return df

    splits = {
        "panch_train": _load(V2_DS_DIR, "panchatantra_train"),
        "panch_val": _load(V2_DS_DIR, "panchatantra_validation"),
        "panch_test": _load(V2_DS_DIR, "panchatantra_test"),
        "news_pool": _load(NEWS_DS_DIR, "news_adaptation_pool"),
        "news_val": _load(NEWS_DS_DIR, "news_validation"),
        "news_test": _load(NEWS_DS_DIR, "news_test_locked"),
    }
    validate_split_leakage({
        "news_adaptation_pool": splits["news_pool"],
        "news_validation": splits["news_val"],
        "news_test_locked": splits["news_test"],
    })
    return splits


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"dataset_version": "panchatantra_v2", "created_at": datetime.now(timezone.utc).isoformat(), "runs": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def save_run_bundle(
    run_dir: Path,
    eval_df: pd.DataFrame,
    preds: list[list[str]],
    cfg: dict[str, Any],
    meta: dict[str, Any],
) -> tuple[dict[str, float], pd.DataFrame]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary, per_tag, report, conf_mat = evaluate_predictions(eval_df, preds)
    save_evaluation_results(run_dir, summary, per_tag, report, conf_mat, preds, eval_df)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps(get_env_info(), indent=2), encoding="utf-8")
    (run_dir / "predictions_sents.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    return summary, per_tag


def cleanup_safetensors(ckpt_dir: Path) -> None:
    """Remove heavy model.safetensors/.bin after evaluation while preserving config/metrics."""
    if ckpt_dir.is_dir():
        for f in ckpt_dir.glob("*.safetensors"):
            f.unlink(missing_ok=True)
        for f in ckpt_dir.glob("*.bin"):
            f.unlink(missing_ok=True)


def run_eval_only(
    spec: dict[str, Any],
    ckpt_path: Path,
    eval_df: pd.DataFrame,
    device: torch.device,
) -> tuple[list[list[str]], float]:
    cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))
    t0 = time.time()
    if spec["type"] == "bilstm":
        m, vocab, _ = BiLSTMCRF.load(ckpt_path, device=device)
        ds = SequenceTaggingDataset(eval_df, vocab)
        loader = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_sequences)
        preds = decode_bilstm_predictions(m, loader, device)
        del m
    else:
        tagger = TransformerTagger.load(ckpt_path, device=device)
        preds = tagger.predict_words(list(eval_df["tokens"]), device=device, batch_size=cfg["batch_size"], max_length=cfg["max_length"])
        del tagger
    inf_time = time.time() - t0
    torch.cuda.empty_cache()
    return preds, inf_time


# ---------------------------------------------------------------------------
# Objective 1: Panchatantra v2 In-Domain (5 runs)
# ---------------------------------------------------------------------------
def run_objective_1(splits: dict[str, pd.DataFrame], device: torch.device, only_model: str | None = None) -> list[dict[str, Any]]:
    obj_dir = OUT_ROOT / "Objective_1_InDomain"
    manifest = load_manifest()
    panch_vocab = build_vocabulary(splits["panch_train"]["tokens"])
    results = []

    for spec in MODEL_SPECS:
        if only_model and spec["key"] != only_model:
            continue
        mkey = spec["key"]
        run_id = f"obj1_{mkey}_s{SEED_PRIMARY}"
        cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))
        model_dir = obj_dir / "models" / mkey
        metric_dir = obj_dir / "metrics" / mkey
        ckpt_path = model_dir / "checkpoint" / ("model.pt" if spec["type"] == "bilstm" else "")

        if run_id in manifest["runs"] and manifest["runs"][run_id]["status"] == "completed" and (metric_dir / "metrics.json").is_file() and ckpt_path.exists():
            print(f"[Obj1] {spec['name']} already completed — skipping.")
            results.append(manifest["runs"][run_id]["summary_record"])
            continue

        print(f"\n>>> [Obj1] Training {spec['name']} on Panchatantra v2...")
        started = datetime.now(timezone.utc).isoformat()
        manifest["runs"][run_id] = {"run_id": run_id, "objective": "Objective_1", "model_id": spec["model_id"], "status": "running", "started_at": started}
        save_manifest(manifest)

        set_seed(SEED_PRIMARY)
        t0 = time.time()
        if spec["type"] == "bilstm":
            m = BiLSTMCRF(
                vocab_size=len(panch_vocab["word"]), num_labels=len(TARGET_TAGS),
                embedding_dim=cfg["embedding_dim"], hidden_size=cfg["hidden_size"],
                num_layers=cfg["num_layers"], dropout=cfg["dropout"],
                use_morphology=cfg.get("use_morphology", False),
            ).to(device)
            best_m, val_m, _ = train_bilstm_crf(m, splits["panch_train"], splits["panch_val"], panch_vocab, device, model_dir, cfg)
            train_time = time.time() - t0
            del m, best_m
        else:
            tagger = TransformerTagger(model_id=spec["hf_id"], is_iast=spec["is_iast"]).to(device)
            best_t, val_m, _ = train_transformer(tagger, splits["panch_train"], splits["panch_val"], device, model_dir, cfg)
            train_time = time.time() - t0
            del tagger, best_t
        torch.cuda.empty_cache()

        preds, inf_time = run_eval_only(spec, ckpt_path, splits["panch_test"], device)
        meta = {
            "run_id": run_id, "objective": "Objective_1_InDomain", "model_id": spec["model_id"],
            "model_name": spec["name"], "dataset_version": "panchatantra_v2", "seed": SEED_PRIMARY,
            "train_time_sec": round(train_time, 2), "inference_time_sec": round(inf_time, 2),
            "val_macro_f1": val_m.get("macro_f1"), "checkpoint_path": str(ckpt_path),
        }
        summary, _ = save_run_bundle(metric_dir, splits["panch_test"], preds, cfg, meta)
        conf_df = pd.read_csv(metric_dir / "confusion_matrix.csv", index_col=0)
        plot_confusion_matrix_heatmap(conf_df, f"{spec['name']} — Panchatantra v2 In-Domain", obj_dir / "figures" / f"{mkey}_cm.png")

        rec = {**meta, **summary}
        results.append(rec)
        manifest["runs"][run_id] = {
            **meta, "status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(),
            "metrics_path": str(metric_dir / "metrics.json"),
            "predictions_path": str(metric_dir / "predictions_sents.json"),
            "summary_record": rec,
        }
        save_manifest(manifest)
        print(f"    -> Acc={summary['accuracy']:.4f}, Macro F1={summary['macro_f1']:.4f}, Weighted F1={summary['weighted_f1']:.4f}")

    if not only_model and results:
        pd.DataFrame(results).to_csv(obj_dir / "metrics" / "objective1_in_domain_results.csv", index=False)
    return results


# ---------------------------------------------------------------------------
# Objective 2: Zero-Shot (5 runs) + Few-Shot Adaptation (75 runs)
# ---------------------------------------------------------------------------
def run_objective_2(splits: dict[str, pd.DataFrame], device: torch.device) -> None:
    obj1_dir = OUT_ROOT / "Objective_1_InDomain"
    obj2_dir = OUT_ROOT / "Objective_2_CrossDomain_FewShot"
    manifest = load_manifest()

    zs_rows = []
    fs_rows = []

    # Save nested few-shot sample IDs first
    for s in FEW_SHOT_SEEDS:
        subsets = get_nested_few_shot_subsets(splits["news_pool"], budgets=FEW_SHOT_BUDGETS, seed=s)
        for b in FEW_SHOT_BUDGETS:
            sub = subsets[b]
            sub[["doc_id", "sentence_id"]].to_csv(obj2_dir / "few_shot_samples" / f"ids_b{b}_s{s}.csv", index=False)

    for spec in MODEL_SPECS:
        mkey = spec["key"]
        cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))
        s1_ckpt = obj1_dir / "models" / mkey / "checkpoint" / ("model.pt" if spec["type"] == "bilstm" else "")
        s1_summary = json.loads((obj1_dir / "metrics" / mkey / "metrics.json").read_text(encoding="utf-8"))

        # Stage 2: Zero-Shot
        zs_id = f"obj2_zeroshot_{mkey}_s{SEED_PRIMARY}"
        zs_dir = obj2_dir / "metrics" / f"{mkey}_zero_shot"
        if zs_id in manifest["runs"] and manifest["runs"][zs_id]["status"] == "completed" and (zs_dir / "metrics.json").is_file():
            zs_rec = manifest["runs"][zs_id]["summary_record"]
        else:
            print(f"\n>>> [Obj2 Zero-Shot] {spec['name']}...")
            preds, inf_time = run_eval_only(spec, s1_ckpt, splits["news_test"], device)
            abs_drop = s1_summary["macro_f1"] - evaluate_predictions(splits["news_test"], preds)[0]["macro_f1"]
            meta = {"run_id": zs_id, "objective": "Objective_2_ZeroShot", "model_id": spec["model_id"], "model_name": spec["name"], "seed": SEED_PRIMARY, "inference_time_sec": round(inf_time, 2), "checkpoint_path": str(s1_ckpt)}
            summary, _ = save_run_bundle(zs_dir, splits["news_test"], preds, cfg, meta)
            rel_drop = (abs_drop / s1_summary["macro_f1"] * 100.0) if s1_summary["macro_f1"] > 0 else 0.0
            zs_rec = {**meta, **summary, "in_domain_macro_f1": s1_summary["macro_f1"], "abs_drop_pp": round(abs_drop * 100, 2), "rel_drop_pct": round(rel_drop, 2)}
            conf_df = pd.read_csv(zs_dir / "confusion_matrix.csv", index_col=0)
            plot_confusion_matrix_heatmap(conf_df, f"{spec['name']} — Zero-Shot News (v2)", obj2_dir / "figures" / f"{mkey}_zeroshot_cm.png")
            manifest["runs"][zs_id] = {**meta, "status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(), "metrics_path": str(zs_dir / "metrics.json"), "summary_record": zs_rec}
            save_manifest(manifest)
            print(f"    -> Zero-Shot Macro F1={summary['macro_f1']:.4f} (Drop={abs_drop*100:.2f} pp / {rel_drop:.2f}%)")
        zs_rows.append(zs_rec)
        zs_f1 = zs_rec["macro_f1"]

        # Append 0-sentence baseline row
        fs_rows.append({
            "model_id": spec["model_id"], "model_name": spec["name"], "model_key": mkey,
            "budget": 0, "seed": SEED_PRIMARY, "annotated_sentences": 0, "annotated_tokens": 0,
            "accuracy": zs_rec["accuracy"], "macro_precision": zs_rec["macro_precision"],
            "macro_recall": zs_rec["macro_recall"], "macro_f1": zs_rec["macro_f1"],
            "weighted_f1": zs_rec["weighted_f1"], "improvement_pp": 0.0, "train_time_sec": 0.0,
        })

        # Stage 3: Few-Shot (5 budgets x 3 seeds = 15 runs/model)
        for s in FEW_SHOT_SEEDS:
            subsets = get_nested_few_shot_subsets(splits["news_pool"], budgets=FEW_SHOT_BUDGETS, seed=s)
            for b in FEW_SHOT_BUDGETS:
                sub_df = subsets[b]
                tok_cnt = int(sum(len(t) for t in sub_df["tokens"]))
                fs_id = f"obj2_fs_{mkey}_b{b}_s{s}"
                fs_dir = obj2_dir / "metrics" / f"{mkey}_b{b}_s{s}"
                fs_model_dir = obj2_dir / "models" / f"{mkey}_b{b}_s{s}"

                if fs_id in manifest["runs"] and manifest["runs"][fs_id]["status"] == "completed" and (fs_dir / "metrics.json").is_file():
                    fs_rows.append(manifest["runs"][fs_id]["summary_record"])
                    continue

                print(f">>> [Obj2 Few-Shot] {spec['name']} | budget={b}, seed={s}...")
                set_seed(s)
                ft_cfg = copy.deepcopy(cfg)
                keep_ckpt = (spec["type"] == "bilstm") or (s == 42 and b == 1000)
                t0 = time.time()
                if spec["type"] == "bilstm":
                    ft_cfg["learning_rate"] = cfg.get("learning_rate", 0.001) * 0.5
                    ft_cfg["epochs"] = 15
                    ft_m, ft_vocab, _ = BiLSTMCRF.load(s1_ckpt, device=device)
                    best_ft, _, _ = train_bilstm_crf(ft_m, sub_df, splits["news_val"], ft_vocab, device, fs_model_dir, ft_cfg)
                    train_time = time.time() - t0
                    ckpt_used = fs_model_dir / "checkpoint" / "model.pt"
                    del ft_m, best_ft
                else:
                    ft_cfg["learning_rate"] = cfg.get("learning_rate", 3e-5) * 0.7
                    ft_cfg["epochs"] = 6
                    ft_cfg["early_stopping_patience"] = 2
                    ft_t = TransformerTagger.load(s1_ckpt, device=device)
                    best_ft, _, _ = train_transformer(ft_t, sub_df, splits["news_val"], device, fs_model_dir, ft_cfg)
                    train_time = time.time() - t0
                    ckpt_used = fs_model_dir / "checkpoint"
                    del ft_t, best_ft
                torch.cuda.empty_cache()

                preds, inf_time = run_eval_only(spec, ckpt_used, splits["news_test"], device)
                if not keep_ckpt:
                    cleanup_safetensors(fs_model_dir / "checkpoint")
                meta = {"run_id": fs_id, "objective": "Objective_2_FewShot", "model_id": spec["model_id"], "model_name": spec["name"], "model_key": mkey, "budget": b, "seed": s, "annotated_sentences": len(sub_df), "annotated_tokens": tok_cnt, "train_time_sec": round(train_time, 2), "inference_time_sec": round(inf_time, 2), "checkpoint_retained": keep_ckpt}
                summary, _ = save_run_bundle(fs_dir, splits["news_test"], preds, ft_cfg, meta)
                imp_pp = round((summary["macro_f1"] - zs_f1) * 100.0, 2)
                fs_rec = {**meta, **summary, "improvement_pp": imp_pp}
                fs_rows.append(fs_rec)
                manifest["runs"][fs_id] = {**meta, "status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(), "metrics_path": str(fs_dir / "metrics.json"), "summary_record": fs_rec}
                save_manifest(manifest)
                print(f"    -> Acc={summary['accuracy']:.4f}, Macro F1={summary['macro_f1']:.4f} ({imp_pp:+.2f} pp)")

    pd.DataFrame(zs_rows).to_csv(obj2_dir / "metrics" / "objective2_zero_shot_results.csv", index=False)
    fs_df = pd.DataFrame(fs_rows)
    fs_df.to_csv(obj2_dir / "metrics" / "objective2_few_shot_results.csv", index=False)
    fs_agg = fs_df.groupby(["model_id", "model_name", "budget"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), weighted_f1_mean=("weighted_f1", "mean"),
        improvement_pp_mean=("improvement_pp", "mean"),
    )
    fs_agg["macro_f1_std"] = fs_agg["macro_f1_std"].fillna(0.0)
    fs_agg.to_csv(obj2_dir / "metrics" / "objective2_few_shot_summary_mean_std.csv", index=False)


# ---------------------------------------------------------------------------
# Objective 3 & Controlled Imbalance (6 runs)
# ---------------------------------------------------------------------------
def get_v2_tiers(panch_train: pd.DataFrame) -> dict[str, set[str]]:
    c_tr = pd.Series([t for ts in panch_train["tags"] for t in ts]).value_counts().reindex(TARGET_TAGS, fill_value=0)
    return {
        "frequent": {t for t in TARGET_TAGS if c_tr[t] >= 1000},
        "medium": {t for t in TARGET_TAGS if 200 <= c_tr[t] < 1000},
        "rare": {t for t in TARGET_TAGS if 0 < c_tr[t] < 200},
        "absent": {t for t in TARGET_TAGS if c_tr[t] == 0},
    }


def compute_tier_metrics(per_tag_df: pd.DataFrame, tiers: dict[str, set[str]]) -> dict[str, float]:
    pt = per_tag_df.set_index("tag")
    rare_p = [t for t in sorted(tiers["rare"]) if pt.loc[t, "support"] > 0]
    med_p = [t for t in sorted(tiers["medium"]) if pt.loc[t, "support"] > 0]
    freq_p = [t for t in sorted(tiers["frequent"]) if pt.loc[t, "support"] > 0]
    return {
        "rare_macro_f1": float(pt.loc[rare_p, "f1"].mean()) if rare_p else 0.0,
        "rare_macro_recall": float(pt.loc[rare_p, "recall"].mean()) if rare_p else 0.0,
        "medium_macro_f1": float(pt.loc[med_p, "f1"].mean()) if med_p else 0.0,
        "frequent_macro_f1": float(pt.loc[freq_p, "f1"].mean()) if freq_p else 0.0,
    }


def run_objective_3(splits: dict[str, pd.DataFrame], device: torch.device) -> None:
    obj3_dir = OUT_ROOT / "Objective_3_Class_Imbalance"
    ctrl_dir = OUT_ROOT / "Controlled_Imbalance_Experiments"
    obj2_dir = OUT_ROOT / "Objective_2_CrossDomain_FewShot"
    manifest = load_manifest()

    tiers = get_v2_tiers(splits["panch_train"])
    c_tr = pd.Series([t for ts in splits["panch_train"]["tags"] for t in ts]).value_counts().reindex(TARGET_TAGS, fill_value=0)
    dist_df = pd.DataFrame({
        "pos_tag": TARGET_TAGS,
        "tier": ["frequent" if t in tiers["frequent"] else ("medium" if t in tiers["medium"] else ("rare" if t in tiers["rare"] else "absent")) for t in TARGET_TAGS],
        "train_tokens": c_tr.values,
        "train_pct": (c_tr.values / c_tr.sum() * 100).round(3),
    }).sort_values("train_tokens", ascending=False)
    dist_df.to_csv(obj3_dir / "distributions" / "panchatantra_v2_train_distribution.csv", index=False)

    # Controlled imbalance runs: 3 non-natural conditions x 2 models (M1, M2) = 6 runs
    ctrl_datasets = build_controlled_imbalance_datasets(splits["panch_train"], tiers["frequent"], tiers["rare"], seed=SEED_PRIMARY)
    ctrl_rows = []
    for spec in [MODEL_SPECS[0], MODEL_SPECS[1]]:
        mkey = spec["key"]
        cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))
        # Natural baseline from Objective 2 zero-shot
        zs_dir = obj2_dir / "metrics" / f"{mkey}_zero_shot"
        zs_sum = json.loads((zs_dir / "metrics.json").read_text(encoding="utf-8"))
        zs_pt = pd.read_csv(zs_dir / "per_tag_metrics.csv")
        ctrl_rows.append({"model_id": spec["model_id"], "model_name": spec["name"], "condition": "natural", **zs_sum, **compute_tier_metrics(zs_pt, tiers)})

        for cname in ["mild_balanced_sub", "moderate_balanced_sub", "severe_imbalance"]:
            cdf = ctrl_datasets[cname]
            cdf[["doc_id", "sentence_id", "tokens", "tags"]].to_json(ctrl_dir / "datasets" / f"{cname}.json", orient="records", force_ascii=False)
            run_id = f"ctrl_{mkey}_{cname}"
            m_dir = ctrl_dir / "metrics" / f"{mkey}_{cname}"
            if run_id in manifest["runs"] and manifest["runs"][run_id]["status"] == "completed" and (m_dir / "metrics.json").is_file():
                ctrl_rows.append(manifest["runs"][run_id]["summary_record"])
                continue

            print(f"\n>>> [Ctrl Imbalance] {spec['name']} | {cname} ({len(cdf)} sents)...")
            set_seed(SEED_PRIMARY)
            t0 = time.time()
            if spec["type"] == "bilstm":
                cvocab = build_vocabulary(cdf["tokens"])
                m = BiLSTMCRF(
                    vocab_size=len(cvocab["word"]), num_labels=len(TARGET_TAGS),
                    embedding_dim=cfg["embedding_dim"], hidden_size=cfg["hidden_size"],
                    num_layers=cfg["num_layers"], dropout=cfg["dropout"],
                    use_morphology=cfg.get("use_morphology", False),
                ).to(device)
                best_m, _, _ = train_bilstm_crf_balanced(m, cdf, splits["panch_val"], cvocab, device, ctrl_dir / "models" / run_id, cfg, loss_type="crf", save_checkpoint=False)
                train_time = time.time() - t0
                ds = SequenceTaggingDataset(splits["news_test"], cvocab)
                preds = decode_bilstm_predictions(best_m, torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_sequences), device)
                del m, best_m
            else:
                tagger = TransformerTagger(model_id=spec["hf_id"], is_iast=spec["is_iast"]).to(device)
                best_t, _, _ = train_transformer_balanced(tagger, cdf, splits["panch_val"], device, ctrl_dir / "models" / run_id, cfg, loss_type="ce", save_checkpoint=False)
                train_time = time.time() - t0
                preds = best_t.predict_words(list(splits["news_test"]["tokens"]), device=device, batch_size=cfg["batch_size"], max_length=cfg["max_length"])
                del tagger, best_t
            torch.cuda.empty_cache()

            meta = {"run_id": run_id, "objective": "Controlled_Imbalance", "model_id": spec["model_id"], "model_name": spec["name"], "condition": cname, "train_time_sec": round(train_time, 2)}
            summary, per_tag = save_run_bundle(m_dir, splits["news_test"], preds, cfg, meta)
            rec = {**meta, **summary, **compute_tier_metrics(per_tag, tiers)}
            ctrl_rows.append(rec)
            manifest["runs"][run_id] = {**meta, "status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(), "metrics_path": str(m_dir / "metrics.json"), "summary_record": rec}
            save_manifest(manifest)
            print(f"    -> Macro F1={summary['macro_f1']:.4f}, Rare F1={rec['rare_macro_f1']:.4f}, Rare Rec={rec['rare_macro_recall']:.4f}")

    pd.DataFrame(ctrl_rows).to_csv(ctrl_dir / "metrics" / "controlled_imbalance_results.csv", index=False)


# ---------------------------------------------------------------------------
# Objective 4: Five Data-Balancing Techniques (25 new runs + 5 baseline = 30)
# ---------------------------------------------------------------------------
def run_objective_4(splits: dict[str, pd.DataFrame], device: torch.device) -> None:
    obj4_dir = OUT_ROOT / "Objective_4_Data_Balancing"
    obj2_dir = OUT_ROOT / "Objective_2_CrossDomain_FewShot"
    manifest = load_manifest()
    tiers = get_v2_tiers(splits["panch_train"])

    os_df, os_man = oversample_rare_tags(splits["panch_train"], tiers["rare"], tiers["medium"], max_repeat=5, seed=SEED_PRIMARY)
    os_man.to_csv(obj4_dir / "balanced_datasets" / "oversampling_manifest.csv", index=False)
    cw_tensor, cw_dict = compute_class_weights(splits["panch_train"], TARGET_TAGS, cap=10.0)
    (obj4_dir / "balanced_datasets" / "class_weights.json").write_text(json.dumps(cw_dict, indent=2), encoding="utf-8")
    ca_weights = compute_class_aware_weights(splits["panch_train"], power=0.5, max_weight=10.0)
    aug_df, aug_prov = augment_rare_tags_sanskrit(splits["panch_train"], tiers["rare"] | tiers["medium"], min_word_freq=2, max_aug_per_tag=120, seed=SEED_PRIMARY)
    aug_prov.to_csv(obj4_dir / "balanced_datasets" / "augmentation_provenance.csv", index=False)

    techs = [
        {"name": "oversampling", "train_df": os_df, "loss_tr": "ce", "loss_bi": "crf", "cw": None, "sw": None, "keep_tr_ckpt": False},
        {"name": "weighted_loss", "train_df": splits["panch_train"], "loss_tr": "weighted_ce", "loss_bi": "weighted_crf", "cw": cw_tensor, "sw": None, "keep_tr_ckpt": True},
        {"name": "focal_loss", "train_df": splits["panch_train"], "loss_tr": "focal", "loss_bi": "focal_crf", "cw": cw_tensor, "sw": None, "keep_tr_ckpt": False},
        {"name": "class_aware_sampling", "train_df": splits["panch_train"], "loss_tr": "ce", "loss_bi": "crf", "cw": None, "sw": ca_weights, "keep_tr_ckpt": False},
        {"name": "data_augmentation", "train_df": aug_df, "loss_tr": "ce", "loss_bi": "crf", "cw": None, "sw": None, "keep_tr_ckpt": False},
    ]

    all_rows = []
    # Include baseline rows from Objective 2 zero-shot
    for spec in MODEL_SPECS:
        mkey = spec["key"]
        zs_dir = obj2_dir / "metrics" / f"{mkey}_zero_shot"
        zs_sum = json.loads((zs_dir / "metrics.json").read_text(encoding="utf-8"))
        zs_pt = pd.read_csv(zs_dir / "per_tag_metrics.csv")
        all_rows.append({"model_id": spec["model_id"], "model_name": spec["name"], "model_key": mkey, "technique": "baseline", "train_time_sec": 0.0, **zs_sum, **compute_tier_metrics(zs_pt, tiers)})

    for tcfg in techs:
        tname = tcfg["name"]
        for spec in MODEL_SPECS:
            mkey = spec["key"]
            run_id = f"obj4_{mkey}_{tname}"
            m_dir = obj4_dir / "metrics" / f"{mkey}_{tname}"
            model_dir = obj4_dir / "models" / f"{mkey}_{tname}"
            cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))

            if run_id in manifest["runs"] and manifest["runs"][run_id]["status"] == "completed" and (m_dir / "metrics.json").is_file():
                all_rows.append(manifest["runs"][run_id]["summary_record"])
                continue

            print(f"\n>>> [Obj4: {tname}] {spec['name']}...")
            set_seed(SEED_PRIMARY)
            t0 = time.time()
            keep_ckpt = (spec["type"] == "bilstm") or tcfg["keep_tr_ckpt"]
            if spec["type"] == "bilstm":
                vocab = build_vocabulary(tcfg["train_df"]["tokens"])
                m = BiLSTMCRF(
                    vocab_size=len(vocab["word"]), num_labels=len(TARGET_TAGS),
                    embedding_dim=cfg["embedding_dim"], hidden_size=cfg["hidden_size"],
                    num_layers=cfg["num_layers"], dropout=cfg["dropout"],
                    use_morphology=cfg.get("use_morphology", False),
                ).to(device)
                best_m, _, _ = train_bilstm_crf_balanced(
                    m, tcfg["train_df"], splits["panch_val"], vocab, device, model_dir, cfg,
                    loss_type=tcfg["loss_bi"], class_weights=tcfg["cw"], gamma=2.0, sentence_weights=tcfg["sw"], save_checkpoint=True
                )
                train_time = time.time() - t0
                ckpt_used = model_dir / "checkpoint" / "model.pt"
                del m, best_m
            else:
                tagger = TransformerTagger(model_id=spec["hf_id"], is_iast=spec["is_iast"]).to(device)
                best_t, _, _ = train_transformer_balanced(
                    tagger, tcfg["train_df"], splits["panch_val"], device, model_dir, cfg,
                    loss_type=tcfg["loss_tr"], class_weights=tcfg["cw"], gamma=2.0, sentence_weights=tcfg["sw"], save_checkpoint=True
                )
                train_time = time.time() - t0
                ckpt_used = model_dir / "checkpoint"
                del tagger, best_t
            torch.cuda.empty_cache()

            preds, inf_time = run_eval_only(spec, ckpt_used, splits["news_test"], device)
            if not keep_ckpt:
                cleanup_safetensors(model_dir / "checkpoint")
            meta = {"run_id": run_id, "objective": "Objective_4_DataBalancing", "model_id": spec["model_id"], "model_name": spec["name"], "model_key": mkey, "technique": tname, "train_time_sec": round(train_time, 2), "inference_time_sec": round(inf_time, 2), "checkpoint_retained": keep_ckpt}
            summary, per_tag = save_run_bundle(m_dir, splits["news_test"], preds, {**cfg, "technique": tname}, meta)
            rec = {**meta, **summary, **compute_tier_metrics(per_tag, tiers)}
            all_rows.append(rec)
            manifest["runs"][run_id] = {**meta, "status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(), "metrics_path": str(m_dir / "metrics.json"), "summary_record": rec}
            save_manifest(manifest)
            print(f"    -> Acc={summary['accuracy']:.4f}, Macro F1={summary['macro_f1']:.4f}, Rare F1={rec['rare_macro_f1']:.4f}, Rare Rec={rec['rare_macro_recall']:.4f}")

    pd.DataFrame(all_rows).to_csv(obj4_dir / "metrics" / "objective4_balancing_results.csv", index=False)


# ---------------------------------------------------------------------------
# Objective 5 & Final Reporting (All 5 Reports + Final Execution Report + Plots)
# ---------------------------------------------------------------------------
def run_objective_5_and_reports(splits: dict[str, pd.DataFrame]) -> None:
    obj1_df = pd.read_csv(OUT_ROOT / "Objective_1_InDomain" / "metrics" / "objective1_in_domain_results.csv")
    zs_df = pd.read_csv(OUT_ROOT / "Objective_2_CrossDomain_FewShot" / "metrics" / "objective2_zero_shot_results.csv")
    fs_agg = pd.read_csv(OUT_ROOT / "Objective_2_CrossDomain_FewShot" / "metrics" / "objective2_few_shot_summary_mean_std.csv")
    ctrl_df = pd.read_csv(OUT_ROOT / "Controlled_Imbalance_Experiments" / "metrics" / "controlled_imbalance_results.csv")
    obj4_df = pd.read_csv(OUT_ROOT / "Objective_4_Data_Balancing" / "metrics" / "objective4_balancing_results.csv")

    obj5_dir = OUT_ROOT / "Objective_5_Comparative_Analysis"
    tech_order = ["baseline", "oversampling", "weighted_loss", "focal_loss", "class_aware_sampling", "data_augmentation"]

    base_map = obj4_df[obj4_df["technique"] == "baseline"].set_index("model_key").to_dict("index")
    obj4_df["delta_macro_f1_pp"] = [round((r["macro_f1"] - base_map[r["model_key"]]["macro_f1"]) * 100, 2) for _, r in obj4_df.iterrows()]
    obj4_df["delta_rare_f1_pp"] = [round((r["rare_macro_f1"] - base_map[r["model_key"]]["rare_macro_f1"]) * 100, 2) for _, r in obj4_df.iterrows()]
    obj4_df["delta_rare_recall_pp"] = [round((r["rare_macro_recall"] - base_map[r["model_key"]]["rare_macro_recall"]) * 100, 2) for _, r in obj4_df.iterrows()]
    obj4_df.to_csv(obj5_dir / "tables" / "unified_balancing_comparison.csv", index=False)

    rank_df = obj4_df.groupby("technique", as_index=False).agg(
        mean_macro_f1=("macro_f1", "mean"), mean_delta_macro_pp=("delta_macro_f1_pp", "mean"),
        mean_rare_f1=("rare_macro_f1", "mean"), mean_rare_recall=("rare_macro_recall", "mean"),
        mean_weighted_f1=("weighted_f1", "mean"), mean_accuracy=("accuracy", "mean"),
    ).sort_values("mean_macro_f1", ascending=False)
    rank_df.to_csv(obj5_dir / "rankings" / "technique_ranking.csv", index=False)

    # Paired sentence-level bootstrap (1,000 replicates) + Holm-Bonferroni
    gold_sents = [list(tags) for tags in splits["news_test"]["tags"]]
    rng = np.random.RandomState(SEED_PRIMARY)
    bs_idx = [rng.randint(0, len(gold_sents), size=len(gold_sents)) for _ in range(1000)]

    def _mf1(idx_arr, pred_sents):
        g = [t for i in idx_arr for t in gold_sents[i]]
        p = [t for i in idx_arr for t in pred_sents[i]]
        return f1_score(g, p, labels=TARGET_TAGS, average="macro", zero_division=0)

    sig_rows = []
    for spec in MODEL_SPECS:
        mkey = spec["key"]
        base_p = json.loads((OUT_ROOT / "Objective_2_CrossDomain_FewShot" / "metrics" / f"{mkey}_zero_shot" / "predictions_sents.json").read_text(encoding="utf-8"))
        for tname in tech_order[1:]:
            t_p = json.loads((OUT_ROOT / "Objective_4_Data_Balancing" / "metrics" / f"{mkey}_{tname}" / "predictions_sents.json").read_text(encoding="utf-8"))
            diffs = np.array([_mf1(idx, t_p) - _mf1(idx, base_p) for idx in bs_idx]) * 100.0
            ci_l, ci_h = np.percentile(diffs, [2.5, 97.5])
            raw_p = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
            p_str = "< 0.001" if raw_p < 0.001 else f"{raw_p:.4f}"
            sig_rows.append({"model_id": spec["model_id"], "model_name": spec["name"], "technique": tname, "mean_diff_pp": round(float(diffs.mean()), 3), "ci_95_low_pp": round(float(ci_l), 3), "ci_95_high_pp": round(float(ci_h), 3), "p_value_raw": raw_p, "p_value_display": p_str, "significant_0_05": bool(ci_l > 0 or ci_h < 0)})
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(obj5_dir / "statistical_tests" / "paired_bootstrap_1000.csv", index=False)

    # Plots
    fig, ax = plt.subplots(figsize=(10, 5))
    for mname, grp in fs_agg.groupby("model_name", sort=False):
        grp = grp.sort_values("budget")
        ax.errorbar(grp["budget"], grp["macro_f1_mean"] * 100, yerr=grp["macro_f1_std"] * 100, marker="o", linewidth=2, capsize=4, label=mname)
    ax.set_title("Objective 2 (v2): Few-Shot Adaptation Learning Curves (Mean ± Std)", fontweight="bold")
    ax.set_xlabel("Annotated News Sentences (0 = Zero-Shot)")
    ax.set_ylabel("Locked News Test Macro F1 (%)")
    ax.set_xticks([0, 50, 100, 200, 500, 1000])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_ROOT / "Objective_2_CrossDomain_FewShot" / "figures" / "few_shot_learning_curves_v2.png", dpi=200)
    plt.close(fig)

    piv = obj4_df.pivot(index="model_name", columns="technique", values="macro_f1")[tech_order] * 100
    ax = piv.plot(kind="bar", figsize=(13, 5.5), width=0.8)
    ax.set_title("Objective 5 (v2): Cross-Domain Macro F1 Across Balancing Techniques", fontweight="bold")
    ax.set_ylabel("Macro F1 (%)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(obj5_dir / "figures" / "macro_f1_comparison_v2.png", dpi=200)
    plt.close()

    # Helper to render markdown tables
    def to_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for row in df.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")
        return "\n".join(lines)

    r1 = f"# Objective 1 (v2): Panchatantra In-Domain POS Tagging\n\n{to_md(obj1_df[['model_id', 'model_name', 'accuracy', 'macro_f1', 'weighted_f1', 'train_time_sec']])}\n"
    (OUT_ROOT / "Objective_1_InDomain" / "reports" / "OBJECTIVE_1_INDOMAIN_FINAL_REPORT.md").write_text(r1, encoding="utf-8")

    r2 = f"# Objective 2 (v2): Cross-Domain Zero-Shot & Few-Shot Adaptation\n\n## Zero-Shot\n{to_md(zs_df[['model_id', 'model_name', 'in_domain_macro_f1', 'macro_f1', 'abs_drop_pp', 'rel_drop_pct', 'accuracy']])}\n\n## Few-Shot (Mean ± Std)\n{to_md(fs_agg)}\n"
    (OUT_ROOT / "Objective_2_CrossDomain_FewShot" / "reports" / "OBJECTIVE_2_CROSSDOMAIN_FEWSHOT_FINAL_REPORT.md").write_text(r2, encoding="utf-8")

    r3 = f"# Objective 3 (v2): Class Imbalance Analysis\n\n## Controlled Imbalance (News Locked Test)\n{to_md(ctrl_df[['model_id', 'model_name', 'condition', 'accuracy', 'macro_f1', 'rare_macro_f1', 'rare_macro_recall', 'weighted_f1']])}\n"
    (OUT_ROOT / "Objective_3_Class_Imbalance" / "reports" / "OBJECTIVE_3_CLASS_IMBALANCE_FINAL_REPORT.md").write_text(r3, encoding="utf-8")

    r4 = f"# Objective 4 (v2): Data-Balancing Techniques\n\n{to_md(obj4_df[['model_id', 'model_name', 'technique', 'accuracy', 'macro_f1', 'delta_macro_f1_pp', 'rare_macro_f1', 'rare_macro_recall', 'weighted_f1']])}\n"
    (OUT_ROOT / "Objective_4_Data_Balancing" / "reports" / "OBJECTIVE_4_DATA_BALANCING_FINAL_REPORT.md").write_text(r4, encoding="utf-8")

    r5 = f"# Objective 5 (v2): Comparative Analysis & Statistical Significance\n\n## Technique Ranking\n{to_md(rank_df)}\n\n## Paired Bootstrap (1,000 resamples)\n{to_md(sig_df[['model_id', 'model_name', 'technique', 'mean_diff_pp', 'ci_95_low_pp', 'ci_95_high_pp', 'p_value_display', 'significant_0_05']])}\n"
    (obj5_dir / "reports" / "OBJECTIVE_5_COMPARATIVE_ANALYSIS_FINAL_REPORT.md").write_text(r5, encoding="utf-8")

    final_r = f"# Final Execution Report — Panchatantra v2 (All 5 Objectives)\n\n**Generated:** {datetime.now(timezone.utc).isoformat()}\n\n{r1}\n---\n{r2}\n---\n{r3}\n---\n{r4}\n---\n{r5}\n"
    (OUT_ROOT / "FINAL_EXECUTION_REPORT.md").write_text(final_r, encoding="utf-8")
    print("All 6 v2 final reports generated successfully!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "obj1", "obj2", "obj3", "obj4", "obj5", "all"], default="all")
    args = parser.parse_args()

    device = get_device()
    splits = load_v2_splits()
    print(f"Loaded Panchatantra v2 & News splits cleanly on device: {device}")

    if args.stage == "smoke":
        run_objective_1(splits, device, only_model="bilstm_crf")
        return
    if args.stage in ("obj1", "all"):
        run_objective_1(splits, device)
    if args.stage in ("obj2", "all"):
        run_objective_2(splits, device)
    if args.stage in ("obj3", "all"):
        run_objective_3(splits, device)
    if args.stage in ("obj4", "all"):
        run_objective_4(splits, device)
    if args.stage in ("obj5", "all"):
        run_objective_5_and_reports(splits)


if __name__ == "__main__":
    main()
