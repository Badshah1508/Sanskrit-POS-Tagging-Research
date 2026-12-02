# Mapping Audit Summary (Quick Reference)

- **Correctly Mapped (23 source tags, 41,834 tokens):** `NP→N`, `NS→NS`, `NV→A`, `KN→NV`, `KKS→NV`, `KP→KP`, `SN→SN`, `SSN→SN`, `SNV→SNV`, `PUNC→PU`, `A→AVN` (medium: contains some `AVP`), `AN→AVN`, `INTF→AVN`, `AUD→AVN`, `ASD→AVN`, `AP→AVN` (medium: 25 `कः`), `ABS→AVU`, `ASMB→AVU`, `KV→AVP`, `DV→DVI`, `SMK→AVC`, `SMKY→AVC`, `SMKP→A`.
- **Incorrectly Mapped / Collision (4 source tags, 1,812 tokens):** `KNV→NV` (278), `AUP→K` (117), `AVK→SAMB` (876), `APY→SAMB` (541).
- **Excluded with Justification (7 tokens / 7 sentences):** `UA` (1), `MISSING_NAN` (6).
- **Artifacts Saved:** All 9 required CSV/MD files in `outputs/Panchatantra_output/MAPPING_AUDIT/`.
