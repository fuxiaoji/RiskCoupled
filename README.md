# RiskCoupled reproducibility code

RiskCoupled builds financial scenarios in three stages: a market–count scale law, quota-preserving discrete diffusion for distressed identities, and a shared-mode loss severity law. This repository contains the research implementation, the MDLM comparator, and the score and figure regeneration scripts.

## Run the data-free checks

With Python 3.10+, install NumPy, SciPy, PyTorch and Matplotlib for your platform. The synthetic checks run on CPU, and the archived wide-stock fit and replay scripts require CUDA. From the repository root, run:

    python reproduce/model_smoke.py --source .
    python RiskCoupled_7_20261204/src/train7.py --help
    python RiskCoupled_7_20261204/src/eval7.py --help

The smoke check compares the archived reverse Bayes calculation and the global severity partition with exact finite calculations. It also checks quota and grade support in generated toy outcomes.

## Research entry points

The industry market–count bridge is implemented in the archived paper model and coupling modules in RiskDiffLM_Paper_20261203/revision_final/. The wide-panel training and evaluation entry points are train7.py, eval7.py, frozen7.py and finance7.py under RiskCoupled_7_20261204/src/. They expect the authorized frozen panel and the prerequisite scale and severity checkpoints at the relative locations used in the code. Training creates new outputs in the corresponding results directory. The public repository ships no checkpoints.

The preprocessing readers expect a user-supplied archive directory via RISKCOUPLED_BARS_ROOT, with annual YYYY_5min.zip archives or the original monthly organization of daily archives. The prepared research configurations and frozen coverage records are separately supplied by the author when access permits. The entry points need the archived format and exact historical inputs to reproduce the original data.

The author acquired A-share five-minute histories through [AKShare](https://akshare.akfamily.xyz/data/stock/stock.html). AKShare is an acquisition interface for upstream providers. A live request can have different availability, coverage or revisions from the frozen snapshot. The target window begins after the selected history cutoff and lasts 60 minutes without crossing a session boundary. The documented protocol includes time-ordered splits, training-only quantiles and zero-width grade masks. The U.S. inputs use the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and [FRED](https://fred.stlouisfed.org/).

The scripts under src/ and reproduce/ can rebuild the article's results when supplied with the separate derived-score inputs and, for the PDF, the article's LaTeX sources. The archive of derived inputs is separate and governed by the applicable data terms. This repository contains no raw returns, score arrays, stock memberships, checkpoints, or submitted manuscripts. The MIT license covers the source code here. It does not grant rights to third-party data.
