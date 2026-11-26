# Signal peptide prediction in eukaryotic proteins

**Laboratory of Bioinformatics 2 – Group 6** · University of Bologna

Mohammadamin Roshan, Mohibuddin Ahmed Umer, Ahmed Abdelhafize, Berkay Oktay Demir, Rida Niaz

Repository: https://github.com/ma-umer/Group6_LOB2

Secretory signal peptides (SPs) are short N-terminal sequences that send a protein into the secretory pathway. They have three regions: a positively charged **n-region**, a hydrophobic **h-region** and a polar **c-region** that ends at the cleavage site, usually with small residues at positions −3 and −1 (**A-x-A** rule).

This project builds and compares two classifiers that predict whether a eukaryotic protein has an SP:
1. a **von Heijne position-specific weight matrix (PSWM)** that scores the cleavage-site region;
2. a **support vector machine (SVM)** trained on 39 physicochemical features of the N-terminus.

The report (`report/Report_LB2_Group6_v4.pdf`) and its supplementary material (`report/Supplementary_LB2_Group6_v4.pdf`) describe the methods and results in detail.

## Results
Benchmark: 221 positives / 1,817 negatives, never used for training or model selection.

| Model | CV MCC (mean ± SE) | Benchmark MCC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| von Heijne (PSWM, θ = 8.63) | 0.664 ± 0.016 | 0.672 | 0.646 | 0.783 | 0.708 | 5.2 % |
| **SVM** (k = 39, C = 1, γ = 1/k) | 0.866 ± 0.015 | **0.866** | **0.897** | **0.864** | **0.880** | **1.2 %** |

CV values are the mean ± standard error over the 5 test folds; for the SVM they come from nested cross-validation.

- The SVM makes about **4× fewer false positives** (22 vs 95) and fewer false negatives (30 vs 48).
- For both models, most false positives are negatives with an **N-terminal transmembrane (TM) helix**, which looks like an h-region: they are 10 % of the negatives but 41 % of the von Heijne FPs and 64 % of the SVM FPs.
- **von Heijne** misses SPs with a non-canonical cleavage region (Ala at −1 in 38 % of the FNs vs 51 % expected; Ile/Val/Phe instead of Leu in the h-region).
- **The SVM** misses long SPs with a weak hydrophobic core (median SP length 25 vs 22 residues).

## Pipeline
| Step | Folder | What it does | Main output |
|---|---|---|---|
| 1 | [`01_data_collection`](01_data_collection) | Downloads reviewed eukaryotic proteins from UniProtKB: 2,956 with an experimental SP (positives), 20,974 without (negatives) | `positive.tsv/.fasta`, `negative.tsv/.fasta` |
| 2 | [`02_data_preparation`](02_data_preparation) | Clusters each set with MMseqs2 (30 % identity, 40 % coverage), keeps one representative per cluster, splits 80/20 into training (5 folds) and benchmark | `cross_validation/{pos,neg}_{train,bench}.tsv` |
| 3 | [`03_data_analysis`](03_data_analysis) | Describes training and benchmark sets: SP length, protein length, amino acid composition vs Swiss-Prot, taxonomy, cleavage-site logos (WebLogo) | `plots/` |
| 4 | [`04_von_heijne`](04_von_heijne) | 15-position PSWM (−13…+2), 5-fold CV with the threshold chosen on a validation fold (best F1); final PSWM with θ fixed on validation fold 5, rebuilt on all 5 folds; benchmark | `model_results/` |
| 5 | [`05_svm`](05_svm) | RBF-SVM on 39 N-terminal features, Random Forest feature ranking, nested 5×4-fold CV; final model by 5-fold CV on the training set; benchmark | `model_results/` |
| 6 | [`06_comparison`](06_comparison) | Benchmark comparison of the two models and error analysis: TM helices among the FPs, logos of the von Heijne FNs, features and SP length of the SVM FNs, errors by kingdom | `comparison_results/` |

Each folder has its own README with the method, results and figures.

## Datasets
| | Positives | Negatives |
|---|---|---|
| Collected | 2,956 | 20,974 |
| After redundancy reduction | 1,101 | 9,082 |
| Training (5 folds) | 880 | 7,265 |
| Benchmark | 221 | 1,817 |

## Key figures

**Data** ([02](02_data_preparation), [03](03_data_analysis))

![Data split](02_data_preparation/data_split_diagram.png)

<p>
<img src="03_data_analysis/plots/signal_peptide_graph.png" alt="SP length" width="440">
<img src="03_data_analysis/plots/comparative_aa_for_sp.png" alt="SP composition vs Swiss-Prot" width="440">
</p>

*Left: SP length in the training and benchmark sets. Right: amino acid composition of the SPs compared with Swiss-Prot.*

**von Heijne** ([04](04_von_heijne))

<p>
<img src="04_von_heijne/model_results/pswm_final.png" alt="Final PSWM" width="440">
<img src="04_von_heijne/model_results/pr_curve_final.png" alt="Threshold selection" width="440">
</p>

*Left: final PSWM (log₂ odds vs Swiss-Prot). Right: precision–recall curve on validation fold 5, used to fix θ = 8.63.*

**SVM** ([05](05_svm))

<p>
<img src="05_svm/model_results/feature_selection_frequency.png" alt="Feature importance" width="440">
<img src="05_svm/model_results/mcc_vs_k_all_rounds.png" alt="MCC vs k" width="440">
</p>

*Left: Random Forest Gini importance over the 5 outer runs. Right: inner-CV MCC as ranked features are added.*

**Benchmark and error analysis** ([06](06_comparison))

<p>
<img src="04_von_heijne/model_results/confusion_matrix_benchmark.png" alt="Confusion matrix, von Heijne" width="300">
<img src="05_svm/model_results/confusion_matrix_benchmark_selected.png" alt="Confusion matrix, SVM" width="300">
<img src="06_comparison/comparison_results/fpr_transmembrane.png" alt="FPR and TM helices" width="300">
</p>
<p>
<img src="06_comparison/comparison_results/logos_vh_false_negatives.png" alt="Logos of von Heijne false negatives" width="440">
<img src="06_comparison/comparison_results/svm_fn_features.png" alt="SVM false negatives" width="440">
</p>

*Top: benchmark confusion matrices (von Heijne, SVM) and false-positive rate with / without an N-terminal TM helix. Bottom: cleavage-site logos of the von Heijne false negatives vs the expected logo, and how the SVM false negatives differ from the training positives, feature by feature.*

## How to run
Run the steps in order from the project folder. Each script finds its inputs through paths relative to its own location.

```
python 01_data_collection/data_collection.py        # run inside 01_data_collection, see its README
mmseqs easy-cluster ...                              # see 02_data_preparation/README.md
python 02_data_preparation/prepare_datasets.py
python 03_data_analysis/data_analysis_combined.py
python 04_von_heijne/von_heijne_method.py           # a few seconds
python 05_svm/svm_model.py                           # nested CV, about 5-20 min depending on the machine
python 06_comparison/compare_models.py               # needs the outputs of 04 and 05
python 06_comparison/extra_figures.py                # data-split diagram and other extra figures
```

### Requirements
`pip install -r requirements.txt`
- Python ≥ 3.10 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `requests`
- [MMseqs2](https://github.com/soedinglab/MMseqs2) for the clustering (step 2)
- for the sequence logos: `weblogo` (WebLogo 3) and [Ghostscript](https://www.ghostscript.com) (`brew install ghostscript` on macOS)

The results were produced with Python 3.13 and scikit-learn 1.9. With other scikit-learn versions the SVM metrics can change by about 0.001–0.002 MCC.

## Repository structure
```
├── 01_data_collection/     data_collection.py, positives/, negatives/
├── 02_data_preparation/    prepare_datasets.py, positive_cluster/, negative_cluster/, cross_validation/
├── 03_data_analysis/       data_analysis_combined.py, plots/
├── 04_von_heijne/          von_heijne_method.py, model_results/
├── 05_svm/                 svm_model.py, run_log.txt, model_results/
├── 06_comparison/          compare_models.py, extra_figures.py, benchmark_curves.py, comparison_results/
└── report/                 main.tex, supplementary.tex, figures/, Report_LB2_Group6_v4.pdf, Supplementary_LB2_Group6_v4.pdf
```

## Figures
All figures in 04–06 share one colour scheme (defined at the top of `04_von_heijne/von_heijne_method.py`): PSWMs use a blue–grey–red scale centred on 0, confusion matrices use the course layout (rows = observed class), and model colours are safe for colour-blind readers.
