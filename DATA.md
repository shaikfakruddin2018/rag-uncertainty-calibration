# Dataset

The retrieval corpus is built from **publicly available annual and quarterly financial
reports** (10-K / 20-F / earnings releases) of semiconductor and logistics companies,
including ASML, Broadcom, Intel, Micron, Nvidia, Qualcomm, Samsung, SK Hynix,
Texas Instruments, TSMC, FedEx, DHL, and Ryder (fiscal years ~2022–2026).

These documents are **copyrighted by their respective companies** and are therefore
**not redistributed in this repository**. The `datasets/` folder is git-ignored.

## Reproducing the corpus

1. Download each company's annual/quarterly report from its official investor-relations page.
2. Place the PDFs under `datasets/<Company>/`.
3. Run the preprocessing + chunking cells in
   [`rag_calibration_experiments.ipynb`](rag_calibration_experiments.ipynb).

## Evaluation set

A 100-item question–answer evaluation set was generated from the corpus chunks
(fact-based and risk-sensitive queries) and used to compute all retrieval, generation,
and calibration metrics reported here.
