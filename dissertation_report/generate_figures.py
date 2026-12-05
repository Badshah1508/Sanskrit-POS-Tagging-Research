"""Generate all publication-quality figures for the SVNIT M.Tech Dissertation Preliminary Report
strictly from verified Panchatantra v2 and News datasets and experimental outputs."""
from pathlib import Path
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path("/home/siba/P25DS023/Cross-Domain-23")
V2_OUT = ROOT / "outputs/Panchatantra_output_v2"
V2_DS = ROOT / "outputs/Panchatantra_output/datasets_v2"
NEWS_DS = ROOT / "outputs/Panchatantra_output/datasets"
FIG_DIR = ROOT / "dissertation_report/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

TARGET_TAGS = [
    "N", "NS", "NV", "KNV", "SN", "SNV", "SNS", "SAM", "SAMY", "SAMP",
    "KP", "UP", "AVN", "AVP", "AVUP", "SAMB", "AVU", "K", "AKV", "AB",
    "AVC", "DVI", "A", "PU"
]


def fig01_dataset_splits():
    splits = [
        ("Panchatantra v2\nTrain", 3928, 30652, "#1f77b4"),
        ("Panchatantra v2\nVal", 764, 6563, "#4c9ed9"),
        ("Panchatantra v2\nTest", 694, 6431, "#7ec0ee"),
        ("News\nAdapt. Pool", 1484, 13544, "#d95f02"),
        ("News\nVal", 370, 3431, "#f28e2b"),
        ("News\nLocked Test", 791, 7324, "#e15759"),
    ]
    labels = [s[0] for s in splits]
    sents = [s[1] for s in splits]
    toks = [s[2] for s in splits]
    colors = [s[3] for s in splits]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(labels))
    b1 = ax1.bar(x, sents, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_title("Sentence Counts Across Source & Target Splits")
    ax1.set_ylabel("Number of Sentences")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(b1, sents):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 70, f"{val:,}", ha="center", va="bottom", fontsize=8)

    b2 = ax2.bar(x, toks, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_title("Token Counts Across Source & Target Splits")
    ax2.set_ylabel("Number of Tokens")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis="y", alpha=0.3)
    for bar, val in zip(b2, toks):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 500, f"{val:,}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig01_dataset_splits.png")
    plt.close(fig)


def fig02_pos_tag_frequency():
    df = pd.read_csv(V2_OUT / "Objective_3_Class_Imbalance/distributions/panchatantra_v2_train_distribution.csv")
    df = df.sort_values("train_tokens", ascending=False)
    tier_colors = {"frequent": "#2b5c8f", "medium": "#e69f00", "rare": "#d55e00", "absent": "#999999"}
    colors = [tier_colors[t] for t in df["tier"]]

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    bars = ax.bar(df["pos_tag"], df["train_tokens"], color=colors, edgecolor="black", linewidth=0.4)
    ax.set_title("Panchatantra v2 Training Set: 24-Tag Token Frequency Distribution")
    ax.set_xlabel("Target POS Tag")
    ax.set_ylabel("Token Count")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=35, ha="right")
    for bar, val in zip(bars, df["train_tokens"]):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, val + 110, f"{val:,}", ha="center", va="bottom", fontsize=7.5)
        else:
            ax.text(bar.get_x() + bar.get_width()/2, 80, "0", ha="center", va="bottom", fontsize=7.5, color="#555555")

    legend_handles = [patches.Patch(color=c, label=k.capitalize()) for k, c in tier_colors.items()]
    ax.legend(handles=legend_handles, title="Frequency Tier", loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig02_pos_tag_frequency.png")
    plt.close(fig)


def fig03_class_imbalance_longtail():
    df = pd.read_csv(V2_OUT / "Objective_3_Class_Imbalance/distributions/panchatantra_v2_train_distribution.csv")
    df = df[df["train_tokens"] > 0].sort_values("train_tokens", ascending=False).reset_index(drop=True)
    cum_pct = df["train_tokens"].cumsum() / df["train_tokens"].sum() * 100.0

    fig, ax1 = plt.subplots(figsize=(10.5, 4.4))
    ax1.bar(df["pos_tag"], df["train_tokens"], color="#3b75af", alpha=0.85, label="Token Count")
    ax1.set_yscale("log")
    ax1.set_ylabel("Token Count (log scale)", color="#3b75af")
    ax1.set_xlabel("Active POS Tags in Panchatantra v2 Train (15 Active Tags)")
    ax1.set_title("Long-Tail Class Imbalance & Cumulative Token Coverage (Max/Min Ratio = 110.2:1)")
    ax1.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30)

    ax2 = ax1.twinx()
    ax2.plot(df["pos_tag"], cum_pct, color="#d62728", marker="o", linewidth=2, label="Cumulative %")
    ax2.set_ylabel("Cumulative Token Share (%)", color="#d62728")
    ax2.set_ylim(0, 105)
    ax2.axhline(90, color="#d62728", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig03_class_imbalance_longtail.png")
    plt.close(fig)


def fig04_source_vs_target_distribution():
    p_train = pd.read_json(V2_DS / "panchatantra_train.json")
    n_test = pd.read_json(NEWS_DS / "news_test_locked.json")
    cp = Counter(t for ts in p_train["tags"] for t in ts)
    cn = Counter(t for ts in n_test["tags"] for t in ts)
    tp, tn = sum(cp.values()), sum(cn.values())

    rows = []
    for t in TARGET_TAGS:
        rows.append({"tag": t, "panch_pct": cp[t] / tp * 100.0, "news_pct": cn[t] / tn * 100.0})
    comp = pd.DataFrame(rows).sort_values("news_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(comp))
    w = 0.4
    ax.bar(x - w/2, comp["panch_pct"], width=w, label="Panchatantra v2 Train (Source)", color="#1f77b4")
    ax.bar(x + w/2, comp["news_pct"], width=w, label="News Locked Test (Target)", color="#ff7f0e")
    ax.set_title("Domain Shift: Source (Panchatantra v2) vs. Target (News Locked Test) Tag Proportions")
    ax.set_ylabel("Percentage of Tokens (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(comp["tag"], rotation=35, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig04_source_vs_target_distribution.png")
    plt.close(fig)


def fig05_research_architecture():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f1fa", ec="#1f4e79"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111111")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))

    box(0.3, 4.7, 2.7, 1.0, "Panchatantra v2 Corpus\n(5,386 sents / 43,646 tokens)\n28→24 Contextual Mapping", fc="#dcebf7")
    box(4.1, 4.7, 2.8, 1.0, "5 Model Architectures\nM1: BiLSTM-CRF\nM2–M5: XLM-R, IndicBERTv2,\nMuRIL, Sanskrit-BERT (IAST)", fc="#e2f0d9")
    box(8.0, 4.7, 2.7, 1.0, "News Target Splits\nPool: 1,484 | Val: 370\nLocked Test: 791 sents", fc="#fce4d6")

    box(0.3, 2.6, 2.3, 1.1, "Objective 1\nIn-Domain POS Tagging\n(5 runs, seed=42)", fc="#fff2cc")
    box(3.0, 2.6, 2.5, 1.1, "Objective 2\nZero-Shot (5) & Few-Shot\n(50–1000 sents × 3 seeds\n= 75 runs)", fc="#fff2cc")
    box(5.9, 2.6, 2.3, 1.1, "Objective 3\nClass Imbalance &\n6 Controlled Runs\n(Natural/Mild/Mod/Severe)", fc="#fff2cc")
    box(8.5, 2.6, 2.2, 1.1, "Objective 4\n5 Data-Balancing Methods\n× 5 Models = 25 New +\n5 Baseline = 30 Runs", fc="#fff2cc")

    box(2.2, 0.5, 6.6, 1.1, "Objective 5: Comparative Analysis & Statistical Significance\nPaired Sentence-Level Bootstrap (n = 1,000), Technique Ranking, 121 Total Runs", fc="#ead1dc", ec="#741b47")

    arrow(3.15, 5.2, 3.95, 5.2)
    arrow(7.85, 5.2, 7.05, 5.2)
    arrow(1.6, 4.55, 1.45, 3.85)
    arrow(5.0, 4.55, 4.25, 3.85)
    arrow(5.6, 4.55, 7.05, 3.85)
    arrow(6.1, 4.55, 9.6, 3.85)
    arrow(1.45, 2.45, 3.2, 1.75)
    arrow(4.25, 2.45, 4.7, 1.75)
    arrow(7.05, 2.45, 6.3, 1.75)
    arrow(9.6, 2.45, 7.8, 1.75)

    ax.set_title("Overall Five-Objective Research Architecture (Panchatantra v2 → Sanskrit News)", pad=8)
    plt.savefig(FIG_DIR / "fig05_research_architecture.png")
    plt.close(fig)


def fig06_mapping_workflow():
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    steps = [
        (0.2, 1.3, 2.0, 1.5, "Raw Panchatantra\n43,653 tokens\n5,393 sentences\n28 source tags"),
        (2.6, 1.3, 2.1, 1.5, "Cleaning & Exclusions\n-85 tokens (7 incomplete\nNaN/UA sentences)\n112 slash-tags split (+78)"),
        (5.1, 1.3, 2.5, 1.5, "Option A Contextual\nMapping (28 → 24)\nKNV→NV (277), AUP→K (107),\nAVK/APY→SAMB, A→AVN/AVP"),
        (8.0, 1.3, 2.8, 1.5, "Verified v2 Splits\n43,646 tokens / 5,386 sents\nTrain: 3,928 | Val: 764 | Test: 694\nZero ID/text leakage"),
    ]
    for i, (x, y, w, h, txt) in enumerate(steps):
        fc = ["#e8f1fa", "#fde9d9", "#e2efda", "#d9e1f2"][i]
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", facecolor=fc, edgecolor="#2f5597", lw=1.3)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=8.3, fontweight="bold")
        if i < len(steps) - 1:
            nx = steps[i+1][0]
            ax.annotate("", xy=(nx - 0.08, y + h/2), xytext=(x + w + 0.08, y + h/2), arrowprops=dict(arrowstyle="->", lw=1.5))

    ax.set_title("Panchatantra v2 Preprocessing, Sentence Reconstruction, and Contextual Tag-Mapping Pipeline")
    plt.savefig(FIG_DIR / "fig06_mapping_workflow.png")
    plt.close(fig)


def fig07_few_shot_curves():
    df = pd.read_csv(V2_OUT / "Objective_2_CrossDomain_FewShot/metrics/objective2_few_shot_summary_mean_std.csv")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for mname, grp in df.groupby("model_name", sort=False):
        grp = grp.sort_values("budget")
        ax.errorbar(grp["budget"], grp["macro_f1_mean"] * 100, yerr=grp["macro_f1_std"] * 100, marker="o", linewidth=2, capsize=4, label=mname)
    ax.set_title("Objective 2 (v2): Few-Shot Adaptation Learning Curves on Locked News Test (Mean ± Std)")
    ax.set_xlabel("Annotated News Sentences (0 = Zero-Shot)")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_xticks([0, 50, 100, 200, 500, 1000])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig07_few_shot_curves.png")
    plt.close(fig)


def fig08_indomain_vs_zeroshot():
    df1 = pd.read_csv(V2_OUT / "Objective_1_InDomain/metrics/objective1_in_domain_results.csv")
    df2 = pd.read_csv(V2_OUT / "Objective_2_CrossDomain_FewShot/metrics/objective2_zero_shot_results.csv")
    m = df1[["model_name", "macro_f1", "accuracy"]].merge(
        df2[["model_name", "macro_f1", "accuracy", "abs_drop_pp", "rel_drop_pct"]],
        on="model_name", suffixes=("_in", "_zs")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(m))
    w = 0.35
    ax1.bar(x - w/2, m["macro_f1_in"] * 100, width=w, label="In-Domain (Panchatantra v2)", color="#1f77b4")
    ax1.bar(x + w/2, m["macro_f1_zs"] * 100, width=w, label="Zero-Shot (News Locked Test)", color="#d62728")
    ax1.set_title("Macro F1: In-Domain vs. Zero-Shot")
    ax1.set_ylabel("Macro F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m["model_name"], rotation=15)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w/2, m["accuracy_in"] * 100, width=w, label="In-Domain (Panchatantra v2)", color="#2ca02c")
    ax2.bar(x + w/2, m["accuracy_zs"] * 100, width=w, label="Zero-Shot (News Locked Test)", color="#ff7f0e")
    ax2.set_title("Token Accuracy: In-Domain vs. Zero-Shot")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m["model_name"], rotation=15)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig08_indomain_vs_zeroshot.png")
    plt.close(fig)


def fig09_controlled_imbalance():
    df = pd.read_csv(V2_OUT / "Controlled_Imbalance_Experiments/metrics/controlled_imbalance_results.csv")
    cond_order = ["natural", "mild_balanced_sub", "moderate_balanced_sub", "severe_imbalance"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for metric, ax, title in [
        ("macro_f1", ax1, "Controlled Imbalance: Macro F1 (%)"),
        ("rare_macro_recall", ax2, "Controlled Imbalance: Rare-Class Recall (%)"),
    ]:
        piv = df.pivot(index="condition", columns="model_name", values=metric).loc[cond_order] * 100
        piv.plot(kind="bar", ax=ax, width=0.72)
        ax.set_title(title)
        ax.set_ylabel("%")
        ax.set_xlabel("")
        ax.set_xticklabels(["Natural", "Mild Bal.", "Moderate Bal.", "Severe Imb."], rotation=15)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Model")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig09_controlled_imbalance.png")
    plt.close(fig)


def fig10_balancing_comparison():
    df = pd.read_csv(V2_OUT / "Objective_5_Comparative_Analysis/tables/unified_balancing_comparison.csv")
    tech_order = ["baseline", "oversampling", "weighted_loss", "focal_loss", "class_aware_sampling", "data_augmentation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    piv1 = df.pivot(index="model_name", columns="technique", values="macro_f1")[tech_order] * 100
    piv1.plot(kind="bar", ax=ax1, width=0.8)
    ax1.set_title("Objective 4: Macro F1 (%) by Technique")
    ax1.set_ylabel("Macro F1 (%)")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.5)

    piv2 = df.pivot(index="model_name", columns="technique", values="rare_macro_f1")[tech_order] * 100
    piv2.plot(kind="bar", ax=ax2, width=0.8)
    ax2.set_title("Objective 4: Rare-Class Macro F1 (%) by Technique")
    ax2.set_ylabel("Rare Macro F1 (%)")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_balancing_comparison.png")
    plt.close(fig)


def fig11_model_technique_heatmap():
    df = pd.read_csv(V2_OUT / "Objective_5_Comparative_Analysis/tables/unified_balancing_comparison.csv")
    tech_order = ["baseline", "oversampling", "weighted_loss", "focal_loss", "class_aware_sampling", "data_augmentation"]
    piv = df.pivot(index="model_name", columns="technique", values="macro_f1")[tech_order] * 100
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(tech_order)))
    ax.set_xticklabels(tech_order, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color="white" if val > 18 else "black", fontsize=8.5, fontweight="bold")
    ax.set_title("Model × Data-Balancing Technique Heatmap (Locked News Test Macro F1 %)")
    fig.colorbar(im, ax=ax, label="Macro F1 (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_model_technique_heatmap.png")
    plt.close(fig)


def fig12_per_tag_f1_obj1():
    models = [("bilstm_crf", "BiLSTM-CRF"), ("xlm_roberta", "XLM-RoBERTa"), ("indicbert", "IndicBERT v2"), ("muril", "MuRIL"), ("sanskrit_bert", "Sanskrit-BERT")]
    dfs = []
    for k, name in models:
        pt = pd.read_csv(V2_OUT / f"Objective_1_InDomain/metrics/{k}/per_tag_metrics.csv")
        pt = pt[pt["support"] > 0][["tag", "f1"]].rename(columns={"f1": name})
        dfs.append(pt.set_index("tag"))
    merged = pd.concat(dfs, axis=1).fillna(0.0) * 100.0
    fig, ax = plt.subplots(figsize=(12, 4.8))
    merged.plot(kind="bar", ax=ax, width=0.82)
    ax.set_title("Objective 1: Per-Tag F1 (%) Across All 5 Models on Panchatantra v2 Test (15 Active Tags)")
    ax.set_ylabel("F1 Score (%)")
    ax.set_xlabel("POS Tag")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=5, loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig12_per_tag_f1_obj1.png")
    plt.close(fig)


def fig13_confusion_matrix_indicbert():
    cm = pd.read_csv(V2_OUT / "Objective_1_InDomain/metrics/indicbert/confusion_matrix.csv", index_col=0)
    active = cm.index[cm.sum(axis=1) > 0]
    cm_act = cm.loc[active, active]
    cm_norm = cm_act.div(cm_act.sum(axis=1).replace(0, 1), axis=0) * 100.0
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(cm_norm.values, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(active)))
    ax.set_xticklabels(active, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(active)))
    ax.set_yticklabels(active, fontsize=8)
    ax.set_xlabel("Predicted Tag")
    ax.set_ylabel("Gold Tag")
    ax.set_title("IndicBERT v2 In-Domain Row-Normalized Confusion Matrix (% on Panchatantra v2 Test)")
    fig.colorbar(im, ax=ax, label="Row %")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig13_confusion_matrix_indicbert.png")
    plt.close(fig)


def fig14_training_time_comparison():
    df1 = pd.read_csv(V2_OUT / "Objective_1_InDomain/metrics/objective1_in_domain_results.csv")
    df4 = pd.read_csv(V2_OUT / "Objective_5_Comparative_Analysis/tables/unified_balancing_comparison.csv")
    df4_t = df4[df4["technique"] != "baseline"]
    piv = df4_t.pivot(index="model_name", columns="technique", values="train_time_sec") / 60.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.bar(df1["model_name"], df1["train_time_sec"] / 60.0, color="#4e79a7")
    ax1.set_title("Objective 1 Training Time (Minutes)")
    ax1.set_ylabel("Minutes")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3)

    piv.plot(kind="bar", ax=ax2, width=0.8)
    ax2.set_title("Objective 4 Training Time by Balancing Method (Minutes)")
    ax2.set_ylabel("Minutes")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig14_training_time_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [
        fig01_dataset_splits,
        fig02_pos_tag_frequency,
        fig03_class_imbalance_longtail,
        fig04_source_vs_target_distribution,
        fig05_research_architecture,
        fig06_mapping_workflow,
        fig07_few_shot_curves,
        fig08_indomain_vs_zeroshot,
        fig09_controlled_imbalance,
        fig10_balancing_comparison,
        fig11_model_technique_heatmap,
        fig12_per_tag_f1_obj1,
        fig13_confusion_matrix_indicbert,
        fig14_training_time_comparison,
    ]:
        fn()
        print("Generated:", fn.__name__)
