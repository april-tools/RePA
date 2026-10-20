# Patching Up Circuit Learning on Images

This repository contains the code necessary to reproduce the results from our paper ["Patching Up Circuit Learning"](placeholder)
accepted at NeurIPS26.

## Organization

During rebuttal, we extended our parameter sharing technique to work with a recently introduced tabular probabilistic circuit called [TabPC](https://github.com/april-tools/tabpc/tree/main) \[1\].
We started from their existing codebase treating it as a new project. As a result, we have two subfolders for this repo which are the exact code
used to run the experiments presented in the paper.

- `image_exp`: contains the code, experiment specification, notebooks, etc. necessary to reproduce our results on image dataset.
- `tabular_exp`: contains the same informations for our results on TabPC (tabular data).

## References

\[1\] Scassola, D., Ponsford, D., Javaloy, A., Saccani, S., Bortolussi, L., Gouk, H., & Vergari, A. (2026). A Sobering Look at Tabular Data Generation via Probabilistic Circuits. Forty-Second Annual Conference on Uncertainty in Artificial Intelligence. Forty-Second Annual Conference on Uncertainty in Artificial Intelligence. <https://openreview.net/forum?id=QndFLaQBSj>
