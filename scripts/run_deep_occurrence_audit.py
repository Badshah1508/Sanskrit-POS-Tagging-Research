"""Deep occurrence-level linguistic verification pass (AUP, AVK, APY, KNV, AP, A, and all 28+1 tags).

Read-only with respect to active pipeline, datasets, and checkpoints.
Writes outputs strictly under outputs/Panchatantra_output/MAPPING_AUDIT/.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path("/home/siba/P25DS023/Cross-Domain-23")
AUDIT_DIR = ROOT / "outputs" / "Panchatantra_output" / "MAPPING_AUDIT"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

raw_p = pd.read_csv(ROOT / "data" / "raw" / "Panchatantra_clean.csv")

# ---------------------------------------------------------------------------
# 1. AUP (117 occurrences)
# ---------------------------------------------------------------------------
AUP_K_WORDS = {"सह", "प्रति", "विना", "समम्", "समं", "सार्धम्", "सार्द्धम्"}
AUP_AVP_WORDS = {"समीपम्", "सहसा", "दूरतः", "दूरात्", "सर्वतः", "पुरतः"}

aup_rows = []
for r in raw_p[raw_p["tag"] == "AUP"].itertuples():
    w = str(r.word)
    if w == "समम्" and r.sentence_id == 444:
        prop, just, conf, dec = "AVP", "Adverbial usage ('equally' among servants)", "High", "contextual_mapping"
    elif w == "प्रति" and r.sentence_id == 3205:
        prop, just, conf, dec = "AVUP", "Distributive 'प्रति अहम्' (praty-aham = daily)", "Medium", "expert_review"
    elif w in AUP_K_WORDS:
        prop, just, conf, dec = "K", f"Case-governing postposition (Karmapravacanīya: {w})", "High", "approve"
    elif w in AUP_AVP_WORDS:
        prop, just, conf, dec = "AVP", f"Spatial/manner adverbial indeclinable ({w})", "High", "contextual_mapping"
    else:
        prop, just, conf, dec = "N", f"Nominal/distance complement ({w})", "Medium", "expert_review"
    aup_rows.append({
        "sentence_id": r.sentence_id, "word_number": r.word_number, "token": w,
        "source_tag": "AUP", "current_target_tag": "UP", "proposed_target_tag": prop,
        "grammatical_justification": just, "confidence": conf, "decision": dec,
        "sentence": r.sentence,
    })
aup_df = pd.DataFrame(aup_rows)
aup_df.to_csv(AUDIT_DIR / "AUP_OCCURRENCE_AUDIT.csv", index=False)

# ---------------------------------------------------------------------------
# 2. AVK (876 occurrences)
# ---------------------------------------------------------------------------
AVK_CLEAR_SAMB = {
    "च", "तत्", "तद्", "यत्", "यद्", "यतः", "तस्मात्", "तस्माद्", "तस्मान्",
    "अतः", "यदि", "किन्तु", "यद्यपि", "तथापि", "अथवा", "यत्कारणम्", "येन",
    "तर्हि", "अन्यथा", "अपरम्", "अपि", "तथा", "यथा", "एवम्",
}
AVK_ADV_AVP = {"तत्र", "यत्र", "अत्र", "पश्चात्"}
AVK_BOUNDARY = {"ततः", "अथ", "यावत्", "तावत्", "तावद्"}

avk_rows = []
for r in raw_p[raw_p["tag"] == "AVK"].itertuples():
    w = str(r.word)
    if w in AVK_CLEAR_SAMB:
        prop, just, conf, dec = "SAMB", f"Clausal/discourse conjunction ({w})", "High", "approve"
    elif w in AVK_ADV_AVP:
        prop, just, conf, dec = "AVP", f"Locative/temporal adverb ({w}) tagged under AVK", "High", "contextual_mapping"
    elif w in AVK_BOUNDARY:
        prop, just, conf, dec = "SAMB", f"Temporal/correlative discourse connector ({w}); AVP vs SAMB boundary", "Medium", "expert_review"
    else:
        prop, just, conf, dec = "SAMB", "Conjunction", "Medium", "expert_review"
    avk_rows.append({
        "sentence_id": r.sentence_id, "word_number": r.word_number, "token": w,
        "source_tag": "AVK", "current_target_tag": "AVN", "proposed_target_tag": prop,
        "grammatical_justification": just, "confidence": conf, "decision": dec,
        "sentence": r.sentence,
    })
avk_df = pd.DataFrame(avk_rows)
avk_df.to_csv(AUDIT_DIR / "AVK_OCCURRENCE_AUDIT.csv", index=False)

# ---------------------------------------------------------------------------
# 3. APY (541 occurrences)
# ---------------------------------------------------------------------------
apy_rows = []
for r in raw_p[raw_p["tag"] == "APY"].itertuples():
    w = str(r.word)
    if w in {"च", "वा", "तथा", "तत्"}:
        prop, just, conf, dec = "SAMB", f"Coordinating/clausal conjunction ({w})", "High", "approve"
    else:  # अपि (2)
        prop, just, conf, dec = "AVN", f"Additive/emphatic particle ({w}), not conjunction", "High", "contextual_mapping"
    apy_rows.append({
        "sentence_id": r.sentence_id, "word_number": r.word_number, "token": w,
        "source_tag": "APY", "current_target_tag": "AVN", "proposed_target_tag": prop,
        "grammatical_justification": just, "confidence": conf, "decision": dec,
        "sentence": r.sentence,
    })
apy_df = pd.DataFrame(apy_rows)
apy_df.to_csv(AUDIT_DIR / "APY_OCCURRENCE_AUDIT.csv", index=False)

# ---------------------------------------------------------------------------
# 4. KNV (278 occurrences)
# ---------------------------------------------------------------------------
knv_rows = []
for r in raw_p[raw_p["tag"] == "KNV"].itertuples():
    w = str(r.word)
    if w == "बलवन्तः":
        prop, just, conf, dec = "KNV", "Taddhitānta secondary derivative (bala + matup)", "High", "expert_review"
    else:
        prop, just, conf, dec = "NV", "Kṛdanta participial adjective (target NV definition)", "High", "approve"
    knv_rows.append({
        "sentence_id": r.sentence_id, "word_number": r.word_number, "token": w,
        "source_tag": "KNV", "current_target_tag": "KNV", "proposed_target_tag": prop,
        "grammatical_justification": just, "confidence": conf, "decision": dec,
        "sentence": r.sentence,
    })
knv_df = pd.DataFrame(knv_rows)
knv_df.to_csv(AUDIT_DIR / "KNV_OCCURRENCE_AUDIT.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Final Decision Table (All 43,653 tokens accounted for)
# ---------------------------------------------------------------------------
def ex(tag: str, word: str | None = None) -> str:
    sub = raw_p[raw_p["tag"].isna()] if tag == "MISSING_NAN" else raw_p[raw_p["tag"] == tag]
    if word is not None:
        sub = sub[sub["word"] == word]
    r = sub.iloc[0]
    return f"[sid={r.sentence_id}] {r.word}: {str(r.sentence)[:95]}"

decision_rows = [
    # Direct / High-confidence unchanged
    ("NP", "All NP tokens", 9690, ex("NP"), "N", "N", "Common noun (Nāmāpadam)", "High", "approve"),
    ("NS", "All NS tokens", 729, ex("NS"), "NS", "NS", "Proper noun (Nāma Saṃjñā)", "High", "approve"),
    ("NV", "All NV tokens", 1958, ex("NV"), "A", "A", "Descriptive adjective (Nāma Viśeṣaṇam -> News A)", "High", "approve"),
    ("KN", "All KN tokens", 2225, ex("KN"), "NV", "NV", "Verbal noun / participle (Kṛdanta -> News NV)", "High", "approve"),
    ("KKS", "All KKS tokens", 1317, ex("KKS"), "NV", "NV", "Converb / participle / infinitive (Kṛdanta -> News NV)", "High", "approve"),
    ("KP", "All KP tokens", 3854, ex("KP"), "KP", "KP", "Finite verb (Tiṅanta)", "High", "approve"),
    ("SN", "All SN tokens", 4768, ex("SN"), "SN", "SN", "General pronoun (Sarvanāma)", "High", "approve"),
    ("SSN", "All SSN tokens", 171, ex("SSN"), "SN", "SN", "Relative/correlative pronoun (avoids News SNS compound collision)", "High", "approve"),
    ("SNV", "All SNV tokens", 386, ex("SNV"), "SNV", "SNV", "Pronominal adjective (Sārvanāmika Viśeṣaṇam)", "High", "approve"),
    ("PUNC", "Clean punctuation (excl. 113 '/' artifacts)", 9300, ex("PUNC"), "PU", "PU", "Punctuation marks and delimiters", "High", "approve"),
    ("PUNC", "Slash-tag artifacts (e.g. 'मित्राणि/NP,')", 113, ex("PUNC", "समुत्पन्ना/KN,"), "PU", "PU", "Upstream comma-attached slash-tag artifact; keep or clean", "Low", "expert_review"),
    ("AN", "All AN tokens", 846, ex("AN"), "AVN", "AVN", "Negative indeclinable (न, मा)", "High", "approve"),
    ("INTF", "All INTF tokens", 305, ex("INTF"), "AVN", "AVN", "Emphatic intensifier particle (एव, नूनम्)", "High", "approve"),
    ("AUD", "All AUD tokens", 348, ex("AUD"), "AVN", "AVN", "Quotative particle (इति)", "High", "approve"),
    ("ASD", "All ASD tokens", 133, ex("ASD"), "AVN", "AVN", "Similarity particle (इव, यथा)", "High", "approve"),
    ("ABS", "All ABS tokens", 87, ex("ABS"), "AVU", "AVU", "Expressive interjection (अहो, धिक्)", "High", "approve"),
    ("ASMB", "All ASMB tokens", 213, ex("ASMB"), "AVU", "AVU", "Vocative address marker (भोः, भो)", "High", "approve"),
    ("KV", "All KV tokens", 401, ex("KV"), "AVP", "AVP", "Adverbial indeclinable (शीघ्रम्, पुनः, नित्यम्)", "High", "approve"),
    ("DV", "All DV tokens", 85, ex("DV"), "DVI", "DVI", "Reduplicated expression (मा मा, धिक् धिक्, शनैः)", "Medium", "approve"),
    ("SMKP", "All SMKP tokens", 56, ex("SMKP"), "A", "A", "Ordinal numeral adjective (प्रथमम्, द्वितीयः)", "High", "approve"),
    ("SMK", "All SMK tokens", 53, ex("SMK"), "AVC", "AVC", "Cardinal numeral (एकः, पञ्च, दश)", "Medium", "approve"),
    ("SMKY", "All SMKY tokens", 97, ex("SMKY"), "AVC", "AVC", "Countable numeral / quantifier (द्वौ, त्रयः)", "Medium", "approve"),
    # Audited Corrections & Mixed Categories
    ("KNV", "277 participial adjectives (परिभ्रमन्, सन्, कुर्वन्)", 277, ex("KNV"), "KNV", "NV", "Kṛdanta participial adjectives belong to target NV, not Taddhitānta KNV", "High", "approve"),
    ("KNV", "1 Taddhitānta token ('बलवन्तः')", 1, ex("KNV", "बलवन्तः"), "KNV", "KNV", "True Taddhitānta (bala + matup)", "High", "expert_review"),
    ("AUP", "107 postpositions (सह, प्रति, विना, समम्, सार्धम्)", 107, ex("AUP", "सह"), "UP", "K", "Case-governing postpositions (Karmapravacanīya)", "High", "approve"),
    ("AUP", "8 adverbials (समीपम्, सहसा, दूरतः, दूरात्, सर्वतः, पुरतः, समम्[444])", 8, ex("AUP", "समीपम्"), "UP", "AVP", "Adverbial indeclinables modifying motion/action", "High", "contextual_mapping"),
    ("AUP", "2 boundary tokens ('प्रति'[3205], 'अन्तरम्'[2550])", 2, ex("AUP", "अन्तरम्"), "UP", "AVUP/N", "Distributive 'प्रति अहम्' (AVUP) and nominal 'अन्तरम्' (N)", "Medium", "expert_review"),
    ("AVK", "652 clausal conjunctions (च, तत्, यत्, यतः, तस्मात्, अतः, यदि, तथा, यथा...)", 652, ex("AVK", "यतः"), "AVN", "SAMB", "Clausal/discourse conjunctions connecting propositions", "High", "approve"),
    ("AVK", "5 locative/temporal adverbs (तत्र, यत्र, अत्र, पश्चात्)", 5, ex("AVK", "तत्र"), "AVN", "AVP", "Locative/temporal adverbs tagged under AVK", "High", "contextual_mapping"),
    ("AVK", "219 temporal/correlative connectors (ततः, अथ, यावत्, तावत्)", 219, ex("AVK", "ततः"), "AVN", "SAMB", "Boundary between discourse conjunction (SAMB) and temporal adverb (AVP)", "Medium", "expert_review"),
    ("APY", "539 coordinating conjunctions (च, वा, तथा, तत्)", 539, ex("APY", "च"), "AVN", "SAMB", "Word/clause coordinating conjunctions", "High", "approve"),
    ("APY", "2 additive particles ('अपि')", 2, ex("APY", "अपि"), "AVN", "AVN", "Additive/emphatic particle, not conjunction", "High", "contextual_mapping"),
    ("AP", "330 interrogative indeclinables (किम्, कथम्, कुतः, क्व, कस्मात्...)", 330, ex("AP", "किम्"), "AVN", "AVN", "Interrogative indeclinables", "Medium", "approve"),
    ("AP", "34 inflected interrogative pronouns/adj (कः, को, का, कीदृक्, कस्मिन्...)", 34, ex("AP", "कः"), "AVN", "SN/SNV", "Inflected interrogative pronouns/determiners", "High", "contextual_mapping"),
    ("AP", "1 misannotated noun ('पाशम्')", 1, ex("AP", "पाशम्"), "AVN", "N", "Source annotation error ('पाशम्' = snare, noun)", "High", "expert_review"),
    ("A", "General particles (अपि, एवम्, हि, नाम, तु, स्म, एव, नूनम्, etc.)", 2920, ex("A", "अपि"), "AVN", "AVN", "General indeclinable particles", "Medium", "approve"),
    ("A", "Adverbials inside A (तत्र, अत्र, कदाचित्, पुनः, अद्य, भूयः, यत्र, तदा, इह)", 554, ex("A", "तत्र"), "AVN", "AVP", "Locative/temporal/manner adverbs inside source A", "Medium", "contextual_mapping"),
    ("A", "Conjunctions/postposition inside A (अथ, यदि, च, वा, अथवा, यतः, अतः, यत्, सह)", 860, ex("A", "अथ"), "AVN", "SAMB/K", "Conjunctions (827) and postposition 'सह' (33) inside source A", "Medium", "expert_review"),
    ("UA", "1 unknown/corrupted token ('प्रतिदिनम्/A')", 1, ex("UA"), "EXCLUDED", "EXCLUDED", "Excluded sentence without label fabrication", "Unresolved", "exclude"),
    ("MISSING_NAN", "6 missing NaN tags", 6, ex("MISSING_NAN"), "EXCLUDED", "EXCLUDED", "Excluded 6 sentences without label fabrication", "Unresolved", "exclude"),
]

dec_df = pd.DataFrame(decision_rows, columns=[
    "source_tag", "individual_token_or_scope", "token_count", "sentence_context",
    "current_target_tag", "proposed_target_tag", "grammatical_justification",
    "confidence", "decision"
])
assert dec_df["token_count"].sum() == len(raw_p), f"Token sum mismatch: {dec_df['token_count'].sum()} != {len(raw_p)}"
dec_df.to_csv(AUDIT_DIR / "FINAL_DECISION_TABLE.csv", index=False)

print("Deep occurrence audit complete! Total accounted tokens:", int(dec_df["token_count"].sum()))
print("AUP breakdown:", aup_df["proposed_target_tag"].value_counts().to_dict())
print("AVK breakdown:", avk_df["proposed_target_tag"].value_counts().to_dict())
print("APY breakdown:", apy_df["proposed_target_tag"].value_counts().to_dict())
print("KNV breakdown:", knv_df["proposed_target_tag"].value_counts().to_dict())
