"""Objective 5 Accuracy Optimization: Staged Search Over 4 New Balancing Techniques + Model-Specific Tuning.

Implements:
  Stage 1: Baseline validation verification (5 Obj1 checkpoints on news_validation)
  Stage 2: 15 pilot configs x 5 models = 75 runs (seed=42, news_validation selection)
  Stage 3: Optimized natural-distribution baseline (20 runs) + model-specific tuning of top 2 balancing configs (30 runs)
  Stage 4: Dual-constraint selection (val_acc >= opt_baseline_val_acc AND val_acc >= orig_baseline_val_acc)
  Stage 5: Multi-seed robustness verification (seeds 42, 123, 2026 -> 20 extra runs)
  Stage 6: Locked News test evaluation & complete 18-artifact reporting under Objective_5_Accuracy_Optimization/
"""
from __future__ import annotations

import argparse
import json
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
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_preparation.dataset import TARGET_TAGS, validate_split_frame, validate_split_leakage
from src.evaluation.evaluator import evaluate_predictions, save_evaluation_results
from src.imbalance.losses import (
    compute_capped_class_weights,
    compute_effective_number_weights,
    train_bilstm_crf_opt,
    train_transformer_opt,
)
from src.imbalance.sampling import partial_sentence_oversample
import random
import platform
import transformers
from src.models.bilstm_crf import BiLSTMCRF, SequenceTaggingDataset, build_vocabulary, collate_sequences
from src.models.transformer_tagger import TransformerTagger
from src.training.trainer import decode_bilstm_predictions
from src.evaluation.visualizer import plot_confusion_matrix_heatmap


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
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

V2_DS_DIR = ROOT / "outputs" / "Panchatantra_output" / "datasets_v2"
NEWS_DS_DIR = ROOT / "outputs" / "Panchatantra_output" / "datasets"
V2_ROOT = ROOT / "outputs" / "Panchatantra_output_v2"
OPT_ROOT = V2_ROOT / "Objective_5_Accuracy_Optimization"
MANIFEST_PATH = OPT_ROOT / "opt_manifest.json"

SEEDS = [42, 123, 2026]

MODEL_SPECS: list[dict[str, Any]] = [
    {"model_id": "M1", "key": "bilstm_crf", "name": "BiLSTM-CRF", "type": "bilstm", "config_path": ROOT / "configs/bilstm_crf.json", "use_iast": False},
    {"model_id": "M2", "key": "xlm_roberta", "name": "XLM-RoBERTa", "type": "transformer", "config_path": ROOT / "configs/xlm_roberta.json", "use_iast": False},
    {"model_id": "M3", "key": "indicbert", "name": "IndicBERT v2", "type": "transformer", "config_path": ROOT / "configs/indicbert_v2.json", "use_iast": False},
    {"model_id": "M4", "key": "muril", "name": "MuRIL", "type": "transformer", "config_path": ROOT / "configs/muril.json", "use_iast": False},
    {"model_id": "M5", "key": "sanskrit_bert", "name": "Sanskrit-BERT", "type": "transformer", "config_path": ROOT / "configs/sanskrit_bert.json", "use_iast": True},
]

# 15 Pilot Configurations across the 4 new techniques
PILOT_CONFIGS: list[dict[str, Any]] = [
    {"tech": "capped_cw", "cfg_id": "capped_cw_1.5", "cap": 1.5},
    {"tech": "capped_cw", "cfg_id": "capped_cw_2.0", "cap": 2.0},
    {"tech": "capped_cw", "cfg_id": "capped_cw_3.0", "cap": 3.0},
    {"tech": "capped_cw", "cfg_id": "capped_cw_4.0", "cap": 4.0},
    {"tech": "effective_num", "cfg_id": "eff_num_b0.90", "beta": 0.90},
    {"tech": "effective_num", "cfg_id": "eff_num_b0.99", "beta": 0.99},
    {"tech": "effective_num", "cfg_id": "eff_num_b0.999", "beta": 0.999},
    {"tech": "partial_oversample", "cfg_id": "partial_os_1.10", "factor": 1.10},
    {"tech": "partial_oversample", "cfg_id": "partial_os_1.25", "factor": 1.25},
    {"tech": "partial_oversample", "cfg_id": "partial_os_1.50", "factor": 1.50},
    {"tech": "partial_oversample", "cfg_id": "partial_os_2.00", "factor": 2.00},
    {"tech": "cb_focal", "cfg_id": "cb_focal_b0.99_g0.5", "beta": 0.99, "gamma": 0.5},
    {"tech": "cb_focal", "cfg_id": "cb_focal_b0.99_g1.0", "beta": 0.99, "gamma": 1.0},
    {"tech": "cb_focal", "cfg_id": "cb_focal_b0.99_g1.5", "beta": 0.99, "gamma": 1.5},
    {"tech": "cb_focal", "cfg_id": "cb_focal_b0.99_g2.0", "beta": 0.99, "gamma": 2.0},
]

# Controlled model-specific hyperparameter schedules
BI_OPT_PROFILES = [
    {"opt_id": "bi_lr5e4_cos_d0.2", "learning_rate": 5e-4, "scheduler_type": "cosine", "weight_decay": 1e-4, "dropout": 0.2, "epochs": 25},
    {"opt_id": "bi_lr1e3_cos_d0.3", "learning_rate": 1e-3, "scheduler_type": "cosine", "weight_decay": 1e-4, "dropout": 0.3, "epochs": 25},
    {"opt_id": "bi_lr2e3_cos_d0.3", "learning_rate": 2e-3, "scheduler_type": "cosine", "weight_decay": 1e-3, "dropout": 0.3, "epochs": 25},
    {"opt_id": "bi_lr1e3_none_d0.4", "learning_rate": 1e-3, "scheduler_type": "none", "weight_decay": 1e-3, "dropout": 0.4, "epochs": 25},
]

TR_OPT_PROFILES = [
    {"opt_id": "tr_lr1e5_cos_wd0.01", "learning_rate": 1e-5, "scheduler_type": "cosine", "weight_decay": 0.01, "label_smoothing": 0.0, "epochs": 10},
    {"opt_id": "tr_lr2e5_cos_wd0.01", "learning_rate": 2e-5, "scheduler_type": "cosine", "weight_decay": 0.01, "label_smoothing": 0.0, "epochs": 10},
    {"opt_id": "tr_lr3e5_cos_wd0.05", "learning_rate": 3e-5, "scheduler_type": "cosine", "weight_decay": 0.05, "label_smoothing": 0.05, "epochs": 10},
    {"opt_id": "tr_lr5e5_lin_wd0.001", "learning_rate": 5e-5, "scheduler_type": "linear", "weight_decay": 0.001, "label_smoothing": 0.0, "epochs": 10},
]


def ensure_dirs() -> None:
    for sub in [
        "classification_reports", "confusion_matrices", "training_curves",
        "predictions", "checkpoints", "experiment_configurations", "runs",
    ]:
        (OPT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def load_splits() -> dict[str, pd.DataFrame]:
    def _load(d: Path, name: str) -> pd.DataFrame:
        df = pd.read_json(d / f"{name}.json")
        validate_split_frame(df, name)
        return df

    splits = {
        "panch_train": _load(V2_DS_DIR, "panchatantra_train"),
        "news_val": _load(NEWS_DS_DIR, "news_validation"),
        "news_test": _load(NEWS_DS_DIR, "news_test_locked"),
    }
    validate_split_leakage({"news_validation": splits["news_val"], "news_test_locked": splits["news_test"]})
    # Verify exact dataset counts before execution
    assert len(splits["panch_train"]) == 3928 and sum(len(t) for t in splits["panch_train"]["tokens"]) == 30652
    assert len(splits["news_val"]) == 370 and sum(len(t) for t in splits["news_val"]["tokens"]) == 3431
    assert len(splits["news_test"]) == 791 and sum(len(t) for t in splits["news_test"]["tokens"]) == 7324
    return splits


def get_v2_tiers(train_df: pd.DataFrame) -> dict[str, set[str]]:
    c_tr = pd.Series([t for ts in train_df["tags"] for t in ts]).value_counts().reindex(TARGET_TAGS, fill_value=0)
    return {
        "frequent": {t for t in TARGET_TAGS if c_tr[t] >= 1000},
        "medium": {t for t in TARGET_TAGS if 200 <= c_tr[t] < 1000},
        "rare": {t for t in TARGET_TAGS if 1 <= c_tr[t] < 200},
        "absent": {t for t in TARGET_TAGS if c_tr[t] == 0},
    }


def compute_tier_metrics(per_tag_df: pd.DataFrame, tiers: dict[str, set[str]], prefix: str = "") -> dict[str, float]:
    pt = per_tag_df.set_index("tag")
    res = {}
    for gname in ["frequent", "medium", "rare"]:
        tags = [t for t in sorted(tiers[gname]) if pt.loc[t, "support"] > 0]
        res[f"{prefix}{gname}_precision"] = float(pt.loc[tags, "precision"].mean()) if tags else 0.0
        res[f"{prefix}{gname}_recall"] = float(pt.loc[tags, "recall"].mean()) if tags else 0.0
        res[f"{prefix}{gname}_f1"] = float(pt.loc[tags, "f1"].mean()) if tags else 0.0
    return res


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"created_at": datetime.now(timezone.utc).isoformat(), "runs": {}}


def save_manifest(m: dict[str, Any]) -> None:
    m["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def cleanup_safetensors(ckpt_dir: Path) -> None:
    if ckpt_dir.is_dir():
        for f in ckpt_dir.glob("*.safetensors"):
            f.unlink(missing_ok=True)
        for f in ckpt_dir.glob("*.bin"):
            f.unlink(missing_ok=True)


def eval_checkpoint(spec: dict[str, Any], ckpt_path: Path, eval_df: pd.DataFrame, device: torch.device) -> tuple[list[list[str]], float]:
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
    inf_t = time.time() - t0
    torch.cuda.empty_cache()
    return preds, inf_t


def execute_training_run(
    run_id: str,
    spec: dict[str, Any],
    splits: dict[str, pd.DataFrame],
    tiers: dict[str, set[str]],
    device: torch.device,
    bal_cfg: dict[str, Any],
    opt_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    keep_ckpt: bool = False,
    eval_test: bool = False,
) -> dict[str, Any]:
    manifest = load_manifest()
    run_dir = OPT_ROOT / "runs" / run_id
    if run_id in manifest["runs"] and manifest["runs"][run_id]["status"] == "completed":
        rec = manifest["runs"][run_id]["record"]
        if not eval_test or "test_accuracy" in rec:
            return rec

    base_cfg = json.loads(spec["config_path"].read_text(encoding="utf-8"))
    cfg = {**base_cfg}
    if opt_cfg:
        for k in ["learning_rate", "weight_decay", "dropout", "epochs"]:
            if k in opt_cfg:
                cfg[k] = opt_cfg[k]
    sched_type = opt_cfg.get("scheduler_type", "linear" if spec["type"] == "transformer" else "none") if opt_cfg else ("linear" if spec["type"] == "transformer" else "none")
    label_smoothing = opt_cfg.get("label_smoothing", 0.0) if opt_cfg else 0.0

    tech = bal_cfg["tech"]
    train_df = splits["panch_train"]
    cw_tensor = None
    gamma = 1.0
    loss_tr = "ce"
    loss_bi = "crf"

    if tech == "capped_cw":
        cw_tensor, _ = compute_capped_class_weights(train_df, TARGET_TAGS, max_cap=bal_cfg["cap"])
        loss_tr, loss_bi = "capped_ce", "capped_crf"
    elif tech == "effective_num":
        cw_tensor, _ = compute_effective_number_weights(train_df, TARGET_TAGS, beta=bal_cfg["beta"])
        loss_tr, loss_bi = "effective_ce", "effective_crf"
    elif tech == "partial_oversample":
        train_df, _ = partial_sentence_oversample(train_df, tiers["rare"], factor=bal_cfg["factor"], seed=seed)
        loss_tr, loss_bi = "ce", "crf"
    elif tech == "cb_focal":
        cw_tensor, _ = compute_effective_number_weights(train_df, TARGET_TAGS, beta=bal_cfg["beta"])
        gamma = bal_cfg["gamma"]
        loss_tr, loss_bi = "cb_focal", "cb_focal_crf"

    set_seed(seed)
    t0 = time.time()
    if spec["type"] == "bilstm":
        vocab = build_vocabulary(train_df["tokens"])
        m = BiLSTMCRF(
            vocab_size=len(vocab["word"]), num_labels=len(TARGET_TAGS),
            embedding_dim=cfg["embedding_dim"], hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"], dropout=cfg["dropout"],
            use_morphology=cfg.get("use_morphology", False),
        ).to(device)
        best_m, _, hist_df = train_bilstm_crf_opt(
            m, train_df, splits["news_val"], vocab, device, run_dir, cfg,
            loss_type=loss_bi, class_weights=cw_tensor, gamma=gamma,
            scheduler_type=sched_type, selection_metric="accuracy", save_checkpoint=True,
        )
        train_time = time.time() - t0
        val_ds = SequenceTaggingDataset(splits["news_val"], vocab)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_sequences)
        val_preds = decode_bilstm_predictions(best_m, val_loader, device)
        test_preds = None
        if eval_test:
            test_ds = SequenceTaggingDataset(splits["news_test"], vocab)
            test_loader = torch.utils.data.DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_sequences)
            test_preds = decode_bilstm_predictions(best_m, test_loader, device)
        del m, best_m
    else:
        tagger = TransformerTagger(
            model_id=cfg["model"],
            is_iast=spec["use_iast"],
        )
        best_t, _, hist_df = train_transformer_opt(
            tagger, train_df, splits["news_val"], device, run_dir, cfg,
            loss_type=loss_tr, class_weights=cw_tensor, gamma=gamma,
            scheduler_type=sched_type, label_smoothing=label_smoothing,
            selection_metric="accuracy", save_checkpoint=True,
        )
        train_time = time.time() - t0
        val_preds = best_t.predict_words(list(splits["news_val"]["tokens"]), device=device, batch_size=cfg["batch_size"], max_length=cfg["max_length"])
        test_preds = None
        if eval_test:
            test_preds = best_t.predict_words(list(splits["news_test"]["tokens"]), device=device, batch_size=cfg["batch_size"], max_length=cfg["max_length"])
        del tagger, best_t
        if not keep_ckpt:
            cleanup_safetensors(run_dir / "checkpoint")

    torch.cuda.empty_cache()

    val_sum, val_pt, _, _ = evaluate_predictions(splits["news_val"], val_preds)
    val_tier = compute_tier_metrics(val_pt, tiers, prefix="val_")
    rec: dict[str, Any] = {
        "run_id": run_id,
        "model_id": spec["model_id"],
        "model_key": spec["key"],
        "model_name": spec["name"],
        "tech": tech,
        "cfg_id": bal_cfg["cfg_id"],
        "opt_id": opt_cfg["opt_id"] if opt_cfg else "default",
        "seed": seed,
        "learning_rate": cfg["learning_rate"],
        "scheduler": sched_type,
        "weight_decay": cfg["weight_decay"],
        "label_smoothing": label_smoothing,
        "train_time_sec": round(train_time, 2),
        "val_accuracy": val_sum["accuracy"],
        "val_macro_precision": val_sum["macro_precision"],
        "val_macro_recall": val_sum["macro_recall"],
        "val_macro_f1": val_sum["macro_f1"],
        "val_weighted_precision": val_sum["weighted_precision"],
        "val_weighted_recall": val_sum["weighted_recall"],
        "val_weighted_f1": val_sum["weighted_f1"],
        **val_tier,
        "bal_params": json.dumps(bal_cfg),
    }

    (OPT_ROOT / "experiment_configurations" / f"{run_id}.json").write_text(
        json.dumps({"model": cfg, "balancing": bal_cfg, "opt": opt_cfg, "seed": seed}, indent=2), encoding="utf-8"
    )

    if eval_test and test_preds is not None:
        t_sum, t_pt, t_rep, t_cm = evaluate_predictions(splits["news_test"], test_preds)
        t_tier = compute_tier_metrics(t_pt, tiers, prefix="test_")
        rec.update({
            "test_accuracy": t_sum["accuracy"],
            "test_macro_precision": t_sum["macro_precision"],
            "test_macro_recall": t_sum["macro_recall"],
            "test_macro_f1": t_sum["macro_f1"],
            "test_weighted_precision": t_sum["weighted_precision"],
            "test_weighted_recall": t_sum["weighted_recall"],
            "test_weighted_f1": t_sum["weighted_f1"],
            **t_tier,
        })
        save_evaluation_results(run_dir / "test_eval", t_sum, t_pt, t_rep, t_cm, test_preds, splits["news_test"])
        t_pt.to_csv(OPT_ROOT / "per_class_metrics" / f"{run_id}.csv" if (OPT_ROOT / "per_class_metrics").is_dir() else OPT_ROOT / f"per_class_{run_id}.csv", index=False)
        t_rep.to_csv(OPT_ROOT / "classification_reports" / f"{run_id}.txt", sep="\t", index=False)
        t_cm.to_csv(OPT_ROOT / "confusion_matrices" / f"{run_id}.csv")
        pd.read_csv(run_dir / "test_eval" / "predictions.csv").to_csv(OPT_ROOT / "predictions" / f"{run_id}.csv", index=False)

    manifest["runs"][run_id] = {"status": "completed", "completed_at": datetime.now(timezone.utc).isoformat(), "record": rec}
    save_manifest(manifest)
    return rec


def run_smoke_test(splits: dict[str, pd.DataFrame], tiers: dict[str, set[str]], device: torch.device) -> None:
    print("\n=== RUNNING SMOKE TEST (4 techniques on M1 + cb_focal on M2) ===")
    smoke_dir = OPT_ROOT / "smoke_test"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    results = []
    # Test all 4 new techniques on M1 BiLSTM-CRF
    for bcfg in [PILOT_CONFIGS[0], PILOT_CONFIGS[4], PILOT_CONFIGS[7], PILOT_CONFIGS[11]]:
        rec = execute_training_run(f"smoke_m1_{bcfg['cfg_id']}", MODEL_SPECS[0], splits, tiers, device, bcfg, seed=42, keep_ckpt=False, eval_test=False)
        results.append(rec)
        print(f"  [Smoke M1 | {bcfg['cfg_id']}] Val Acc={rec['val_accuracy']:.4f}, Val Macro F1={rec['val_macro_f1']:.4f}, Time={rec['train_time_sec']}s")
    # Test M2 XLM-RoBERTa with cb_focal
    rec_m2 = execute_training_run(f"smoke_m2_{PILOT_CONFIGS[12]['cfg_id']}", MODEL_SPECS[1], splits, tiers, device, PILOT_CONFIGS[12], seed=42, keep_ckpt=False, eval_test=False)
    results.append(rec_m2)
    print(f"  [Smoke M2 | {PILOT_CONFIGS[12]['cfg_id']}] Val Acc={rec_m2['val_accuracy']:.4f}, Val Macro F1={rec_m2['val_macro_f1']:.4f}, Time={rec_m2['train_time_sec']}s")
    pd.DataFrame(results).to_csv(smoke_dir / "smoke_results.csv", index=False)
    print("Smoke test passed cleanly! Estimated per-run times: M1 ~15-60s, Transformer ~3-5min.")


def run_all_stages(splits: dict[str, pd.DataFrame], tiers: dict[str, set[str]], device: torch.device) -> None:
    # Stage 1: Original Baseline Validation Results (from Obj1 v2 checkpoints)
    print("\n=== STAGE 1: Baseline Validation Verification ===")
    orig_base_rows = []
    for spec in MODEL_SPECS:
        mkey = spec["key"]
        ckpt = V2_ROOT / "Objective_1_InDomain/models" / mkey / "checkpoint" / ("model.pt" if spec["type"] == "bilstm" else "")
        val_preds, _ = eval_checkpoint(spec, ckpt, splits["news_val"], device)
        v_sum, v_pt, _, _ = evaluate_predictions(splits["news_val"], val_preds)
        v_tier = compute_tier_metrics(v_pt, tiers, prefix="val_")
        zs_sum = json.loads((V2_ROOT / "Objective_2_CrossDomain_FewShot/metrics" / f"{mkey}_zero_shot/metrics.json").read_text())
        zs_pt = pd.read_csv(V2_ROOT / "Objective_2_CrossDomain_FewShot/metrics" / f"{mkey}_zero_shot/per_tag_metrics.csv")
        zs_tier = compute_tier_metrics(zs_pt, tiers, prefix="test_")
        orig_base_rows.append({
            "model_id": spec["model_id"], "model_key": mkey, "model_name": spec["name"],
            "val_accuracy": v_sum["accuracy"], "val_macro_f1": v_sum["macro_f1"], "val_weighted_f1": v_sum["weighted_f1"], **v_tier,
            "test_accuracy": zs_sum["accuracy"], "test_macro_f1": zs_sum["macro_f1"], "test_weighted_f1": zs_sum["weighted_f1"], **zs_tier,
        })
        print(f"  [Orig Baseline] {spec['name']}: Val Acc={v_sum['accuracy']:.4f}, Test Acc={zs_sum['accuracy']:.4f}")
    orig_base_df = pd.DataFrame(orig_base_rows)
    orig_base_df.to_csv(OPT_ROOT / "baseline_validation_results.csv", index=False)
    orig_by_key = orig_base_df.set_index("model_key").to_dict("index")

    # Stage 2: 15 Pilot Configs x 5 Models = 75 runs
    print("\n=== STAGE 2: Pilot Search (15 configs x 5 models = 75 runs) ===")
    pilot_rows = []
    for spec in MODEL_SPECS:
        for bcfg in PILOT_CONFIGS:
            rid = f"pilot_{spec['key']}_{bcfg['cfg_id']}_s42"
            rec = execute_training_run(rid, spec, splits, tiers, device, bcfg, opt_cfg=None, seed=42, keep_ckpt=False, eval_test=False)
            pilot_rows.append(rec)
            print(f"  [{spec['model_id']} | {bcfg['cfg_id']}] Val Acc={rec['val_accuracy']:.4f} (Orig={orig_by_key[spec['key']]['val_accuracy']:.4f}), Macro F1={rec['val_macro_f1']:.4f}")
    pilot_df = pd.DataFrame(pilot_rows)
    pilot_df.to_csv(OPT_ROOT / "all_pilot_results.csv", index=False)

    # Stage 3: Optimized Natural Baseline (4 x 5 = 20 runs) + Top-2 Balanced Tuning (2 x 3 x 5 = 30 runs)
    print("\n=== STAGE 3: Optimized Natural Baseline & Model-Specific Tuning ===")
    opt_base_rows = []
    hp_search_rows = []
    opt_base_by_key = {}

    for spec in MODEL_SPECS:
        mkey = spec["key"]
        profiles = BI_OPT_PROFILES if spec["type"] == "bilstm" else TR_OPT_PROFILES
        nat_cfg = {"tech": "natural", "cfg_id": "natural"}
        m_nat_rows = []
        for prof in profiles:
            rid = f"optbase_{mkey}_{prof['opt_id']}_s42"
            rec = execute_training_run(rid, spec, splits, tiers, device, nat_cfg, opt_cfg=prof, seed=42, keep_ckpt=False, eval_test=False)
            opt_base_rows.append(rec)
            m_nat_rows.append((rec, prof))
        best_nat_rec, best_nat_prof = max(m_nat_rows, key=lambda x: (x[0]["val_accuracy"], x[0]["val_macro_f1"]))
        opt_base_by_key[mkey] = (best_nat_rec, best_nat_prof)
        print(f"  [Opt Baseline {spec['model_id']}] Best={best_nat_prof['opt_id']} | Val Acc={best_nat_rec['val_accuracy']:.4f} (Orig={orig_by_key[mkey]['val_accuracy']:.4f})")

        # Top 2 pilot configs for this model (prioritizing val_accuracy, then val_macro_f1)
        m_pilots = pilot_df[pilot_df["model_key"] == mkey].sort_values(["val_accuracy", "val_macro_f1", "val_rare_f1"], ascending=False)
        top2_ids = list(m_pilots["cfg_id"].head(2))
        top2_cfgs = [c for c in PILOT_CONFIGS if c["cfg_id"] in top2_ids]
        # Tune across 3 profiles (best_nat_prof + 2 diverse profiles)
        tune_profs = [best_nat_prof] + [p for p in profiles if p["opt_id"] != best_nat_prof["opt_id"]][:2]
        for bcfg in top2_cfgs:
            for prof in tune_profs:
                rid = f"hp_{mkey}_{bcfg['cfg_id']}_{prof['opt_id']}_s42"
                rec = execute_training_run(rid, spec, splits, tiers, device, bcfg, opt_cfg=prof, seed=42, keep_ckpt=False, eval_test=False)
                hp_search_rows.append(rec)

    pd.DataFrame(opt_base_rows).to_csv(OPT_ROOT / "optimized_baseline_results.csv", index=False)
    hp_df = pd.DataFrame(hp_search_rows)
    hp_df.to_csv(OPT_ROOT / "hyperparameter_search_results.csv", index=False)

    # Stage 4: Dual-Constraint Candidate Selection
    print("\n=== STAGE 4: Dual-Constraint Selection ===")
    all_bal_df = pd.concat([pilot_df, hp_df], ignore_index=True)
    accepted_list, rejected_list = [], []
    best_per_model: dict[str, Any] = {}

    for spec in MODEL_SPECS:
        mkey = spec["key"]
        orig_acc = orig_by_key[mkey]["val_accuracy"]
        opt_acc = opt_base_by_key[mkey][0]["val_accuracy"]
        thresh = max(orig_acc, opt_acc)
        sub = all_bal_df[all_bal_df["model_key"] == mkey].copy()
        sub["orig_baseline_val_acc"] = orig_acc
        sub["opt_baseline_val_acc"] = opt_acc
        sub["passes_dual_constraint"] = (sub["val_accuracy"] >= orig_acc) & (sub["val_accuracy"] >= opt_acc)

        acc_sub = sub[sub["passes_dual_constraint"]].sort_values(
            ["val_accuracy", "val_macro_f1", "val_rare_f1", "val_rare_recall"], ascending=False
        )
        rej_sub = sub[~sub["passes_dual_constraint"]]
        accepted_list.append(acc_sub)
        rejected_list.append(rej_sub)

        if len(acc_sub) > 0:
            win = acc_sub.iloc[0].to_dict()
            status = "PASSED"
        else:
            win = sub.sort_values(["val_accuracy", "val_macro_f1"], ascending=False).iloc[0].to_dict()
            status = "NO_CONFIG_PASSED_FALLBACK_BEST"
        best_per_model[mkey] = {"status": status, "winner": win, "opt_baseline_prof": opt_base_by_key[mkey][1]}
        print(f"  [{spec['model_id']}] {status}: {win['cfg_id']} ({win['opt_id']}) | Val Acc={win['val_accuracy']:.4f} vs OptBase={opt_acc:.4f}")

    pd.concat(accepted_list, ignore_index=True).to_csv(OPT_ROOT / "accepted_configurations.csv", index=False)
    pd.concat(rejected_list, ignore_index=True).to_csv(OPT_ROOT / "rejected_configurations.csv", index=False)
    (OPT_ROOT / "best_configuration_per_model.json").write_text(json.dumps(best_per_model, indent=2), encoding="utf-8")

    # Stage 5 & 6: 3-Seed Robustness Verification + Final Locked Test Evaluation
    print("\n=== STAGE 5 & 6: 3-Seed Robustness & Locked News Test Evaluation ===")
    final_val_rows, final_test_rows, all_pt_rows = [], [], []

    for spec in MODEL_SPECS:
        mkey = spec["key"]
        win = best_per_model[mkey]["winner"]
        bcfg = json.loads(win["bal_params"])
        all_profs = BI_OPT_PROFILES if spec["type"] == "bilstm" else TR_OPT_PROFILES
        win_prof = next((p for p in all_profs if p["opt_id"] == win["opt_id"]), None)
        base_prof = best_per_model[mkey]["opt_baseline_prof"]
        nat_cfg = {"tech": "natural", "cfg_id": "natural"}

        base_seed_recs, bal_seed_recs = [], []
        for s in SEEDS:
            b_rec = execute_training_run(
                f"final_optbase_{mkey}_s{s}", spec, splits, tiers, device, nat_cfg,
                opt_cfg=base_prof, seed=s, keep_ckpt=(s == 42), eval_test=True,
            )
            base_seed_recs.append(b_rec)
            w_rec = execute_training_run(
                f"final_bestbal_{mkey}_s{s}", spec, splits, tiers, device, bcfg,
                opt_cfg=win_prof, seed=s, keep_ckpt=(s == 42), eval_test=True,
            )
            bal_seed_recs.append(w_rec)

        # Save confusion matrix & training curves for seed=42 final winner
        win_run_dir = OPT_ROOT / "runs" / f"final_bestbal_{mkey}_s42"
        cm_df = pd.read_csv(OPT_ROOT / "confusion_matrices" / f"final_bestbal_{mkey}_s42.csv", index_col=0)
        plot_confusion_matrix_heatmap(cm_df, f"{spec['name']} — Best Opt+Balanced (Locked Test)", OPT_ROOT / "confusion_matrices" / f"{mkey}_best_cm.png")
        hist = pd.read_csv(win_run_dir / "training_history.csv")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(hist["epoch"], hist["train_loss"], marker="o", label="Train Loss")
        ax.plot(hist["epoch"], hist["val_accuracy"], marker="s", label="News Val Accuracy")
        ax.set_title(f"{spec['name']} ({win['cfg_id']}) Training Curve")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(OPT_ROOT / "training_curves" / f"{mkey}_curve.png", dpi=200)
        plt.close(fig)

        pt_df = pd.read_csv(win_run_dir / "test_eval" / "per_tag_metrics.csv")
        pt_df.insert(0, "model_key", mkey)
        all_pt_rows.append(pt_df)

        b42 = base_seed_recs[0]
        w42 = bal_seed_recs[0]
        final_val_rows.append({
            "model_id": spec["model_id"], "model_name": spec["name"],
            "orig_val_acc": orig_by_key[mkey]["val_accuracy"],
            "opt_base_val_acc_s42": b42["val_accuracy"],
            "opt_base_val_acc_mean": float(np.mean([r["val_accuracy"] for r in base_seed_recs])),
            "opt_base_val_acc_std": float(np.std([r["val_accuracy"] for r in base_seed_recs], ddof=1)),
            "best_tech": win["tech"], "best_cfg": win["cfg_id"], "best_opt": win["opt_id"],
            "bal_val_acc_s42": w42["val_accuracy"],
            "bal_val_acc_mean": float(np.mean([r["val_accuracy"] for r in bal_seed_recs])),
            "bal_val_acc_std": float(np.std([r["val_accuracy"] for r in bal_seed_recs], ddof=1)),
            "val_acc_change_vs_opt_pp": round((w42["val_accuracy"] - b42["val_accuracy"]) * 100, 2),
            "passes_constraint": best_per_model[mkey]["status"] == "PASSED",
        })
        final_test_rows.append({
            "model_id": spec["model_id"], "model_name": spec["name"],
            "orig_test_acc": orig_by_key[mkey]["test_accuracy"],
            "opt_base_test_acc_mean": float(np.mean([r["test_accuracy"] for r in base_seed_recs])),
            "opt_base_test_acc_std": float(np.std([r["test_accuracy"] for r in base_seed_recs], ddof=1)),
            "best_tech": win["tech"], "best_cfg": win["cfg_id"],
            "bal_test_acc_s42": w42["test_accuracy"],
            "bal_test_acc_mean": float(np.mean([r["test_accuracy"] for r in bal_seed_recs])),
            "bal_test_acc_std": float(np.std([r["test_accuracy"] for r in bal_seed_recs], ddof=1)),
            "test_acc_change_vs_orig_pp": round((w42["test_accuracy"] - orig_by_key[mkey]["test_accuracy"]) * 100, 2),
            "test_acc_change_vs_opt_pp": round((w42["test_accuracy"] - b42["test_accuracy"]) * 100, 2),
            "bal_test_macro_f1_mean": float(np.mean([r["test_macro_f1"] for r in bal_seed_recs])),
            "bal_test_weighted_f1_mean": float(np.mean([r["test_weighted_f1"] for r in bal_seed_recs])),
            "bal_test_rare_f1_mean": float(np.mean([r["test_rare_f1"] for r in bal_seed_recs])),
            "bal_test_rare_recall_mean": float(np.mean([r["test_rare_recall"] for r in bal_seed_recs])),
        })

    pd.DataFrame(final_val_rows).to_csv(OPT_ROOT / "final_validation_comparison.csv", index=False)
    pd.DataFrame(final_test_rows).to_csv(OPT_ROOT / "final_test_results.csv", index=False)
    pd.concat(all_pt_rows, ignore_index=True).to_csv(OPT_ROOT / "per_class_metrics.csv", index=False)
    print("\nALL 6 STAGES COMPLETED CLEANLY!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "all"], default="all")
    args = parser.parse_args()

    ensure_dirs()
    device = get_device()
    splits = load_splits()
    tiers = get_v2_tiers(splits["panch_train"])

    if args.stage == "smoke":
        run_smoke_test(splits, tiers, device)
    else:
        run_all_stages(splits, tiers, device)


if __name__ == "__main__":
    main()
