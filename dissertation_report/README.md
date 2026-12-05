# M.Tech Dissertation Preliminary Report (SVNIT Surat)

**Title:** Cross-Domain Generalization and Few-Shot Adaptation for Sanskrit POS Tagging  
**Author:** Badashah Kumar (Admn. No.: P25DS023)  
**Supervisor:** Dr. Siba Sankar Sahu, Assistant Professor, CSE, SVNIT Surat  

## Compilation Instructions
```bash
cd /home/siba/P25DS023/Cross-Domain-23/dissertation_report
export PATH="/home/siba/.TinyTeX/bin/x86_64-linux:$PATH"
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```
The compiled PDF is saved at `dissertation_report/main.pdf` (and copied to `dissertation_report/build/P25DS023_Dissertation_Preliminary_Report.pdf`).

## Font Note
`main.tex` checks for `Times New Roman` and automatically falls back to `Liberation Serif` (a metric-compatible Times New Roman substitute with full Regular, Bold, Italic, and Bold-Italic weights) when `Times New Roman` is absent.

## Research Evidence Audit
- **Completed & Verified (121/121 runs):** All Panchatantra v2 experiments under `outputs/Panchatantra_output_v2/` (`Objective 1`: 5 runs; `Objective 2`: 5 zero-shot + 75 few-shot runs; `Objective 3 Controlled`: 6 runs; `Objective 4`: 25 new balancing + 5 baseline runs; `Objective 5`: paired bootstrap $n=1,000$ & rankings).
- **Superseded (Excluded from v2 Findings):** `outputs/Panchatantra_output/` (v1) and `outputs/experiments/` (Literature_Corpus).
- **Pending:** None for the 121-run Panchatantra v2 preliminary benchmark; Semester IV extensions are outlined in Chapter 6.
