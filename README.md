# Independent re-analysis of PCA, t-SNE, and SVM methods from a PNAS study

This repository contains an independent re-analysis of the dimensionality reduction and machine learning workflows (PCA, t-SNE, and SVM classification) reported in the following publication:

Wei, H., Huang, Y., Santiago, P. J., Labachyan, K. E., Ronaghi, S., Banda Magana, M. P., Huang, Y.-H., Jiang, S. C., Hochbaum, A. I., and Ragan, R.
*Decoding the metabolic response of Escherichia coli for sensing trace heavy metals in water.* Proceedings of the National Academy of Sciences, **120**(7), e2210061120 (2023).  
https://doi.org/10.1073/pnas.2210061120

---

## Repository structure

- Jupyter notebooks contain the analysis and visualization workflows
- `routine.py` provides shared helper functions used across notebooks
- `Figures/` contains figures generated during the analysis

---

## Data availability

The datasets used in this re-analysis are publicly available via Zenodo:

https://doi.org/10.5281/zenodo.7109184

Due to size and organization considerations, data files are not included directly in this repository. The notebooks assume access to the publicly available datasets and include example loading logic where applicable.

---

## Reproducibility notes

This repository is provided to support transparency and independent verification of the computational methods reported in the original study.

---

## Citation

If you use or adapt this code, please cite the original publication:

Wei, H. et al. *Decoding the metabolic response of Escherichia coli for sensing trace heavy metals in water.*
Proceedings of the National Academy of Sciences **120**, e2210061120 (2023).  
https://doi.org/10.1073/pnas.2210061120
