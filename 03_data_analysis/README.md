# 03 – Data analysis

`data_analysis_combined.py` describes the training and benchmark sets from `02_data_preparation` before any model is built. It produces the five descriptions the course asks for (Practical session I, part C), each for the training and the benchmark set separately:

| Required by the slides | Figure |
|---|---|
| SP length distribution | `signal_peptide_graph.png` |
| Protein length, positives vs negatives | `protein_length_comparison.png` |
| Amino acid composition of SPs vs SwissProt (combined barplot) | `comparative_aa_for_sp.png` |
| Taxonomy, kingdom and species level | `taxonomic_classification_{training,benchmark}.png` |
| Sequence logos of the SP cleavage site [−13, +2] (WebLogo) | `logo_{training,benchmark}.png` |

It also draws the N-terminal hydrophobicity profile of positives and negatives (`hydrophobicity_profile.png`). This is the data behind the schematic "Hydrophobicity: positives vs negatives" in the SVM slides.

```
python 03_data_analysis/data_analysis_combined.py      # figures and motif tables go to plots/
```
Requires `pandas`, `numpy`, `matplotlib`. The logos need `weblogo` (WebLogo 3, `pip install weblogo`) and Ghostscript. Without them, the script still writes `motifs_*.fasta`, which can be uploaded to [weblogo.berkeley.edu](https://weblogo.berkeley.edu).

The main point of this step is to check that the **training and benchmark sets look alike**. They do in every respect below, so benchmark performance can be compared fairly with cross-validation.

## 1. Signal peptide length

![SP length](plots/signal_peptide_graph.png)

*One bar per SP length (% of the set's signal peptides). Dashed line = median, shaded band = central 50 %. SPs longer than 45 residues (10 in training, 2 in benchmark) are counted but not drawn.*

Signal peptides are 14–83 residues long in training (14–56 in benchmark). Both sets have a median of **22**; the central 50 % is 19–25 residues in training and 19–26 in benchmark, and the mean is 22.9 ± 6.1 (training) and 23.1 ± 5.7 (benchmark). About 91 % are 14–30 residues long, and 98 % of the training SPs are at most 40 residues long. The long tail (> 40 aa) is made of a few unusual proteins.

## 2. Amino acid composition of signal peptides

![AA composition](plots/comparative_aa_for_sp.png)

*Residue frequencies (%) in the signal peptides (residues 1 to the cleavage site) and in SwissProt. Residues are grouped by property, as in the course slides.*

The background is the UniProtKB/Swiss-Prot composition from the Expasy release statistics, the same one used for the PSWM in `04_von_heijne`. Compared with it, signal peptides are strongly enriched in **Leu** (about 22 % vs 10 %) and **Ala** (14–15 % vs 8 %). They are also enriched in Met (6 % vs 2.4 %), Val, Phe, Cys and Trp: the hydrophobic residues of the h-region. Ser is slightly enriched (7.5 % vs 6.6 %), as expected from the polar c-region. Charged residues (**D, E, K**) and Asn, Gln, Tyr are strongly depleted. Arg is less depleted than the other charged residues, consistent with the positively charged n-region. Ile is depleted (4.2–4.6 % vs 6.0 %) even though it is hydrophobic. Training and benchmark compositions are almost identical.

## 3. Cleavage-site motif

![Training logo](plots/logo_training.png)
![Benchmark logo](plots/logo_benchmark.png)

*WebLogo 3 sequence logos of the 15-residue window from −13 to +2 around the cleavage site (880 training and 221 benchmark signal peptides). Stack height = information content in bits; letter colours: hydrophobic black, polar green, basic blue, acidic red. Both logos use the same 0–2.5-bit axis.*

Both sets show:
- a **hydrophobic h-region** (−13 to −6) dominated by Leu, with Val, Ala and Phe;
- the **(A/V)-X-A rule**: small residues at −3 (Ala, Val, Ser, Gly, Thr, Cys) and −1 (Ala first, then Gly, Ser, Cys);
- almost no conservation after the cleavage site (+1, +2).

This is the same window used to build the PSWM in `04_von_heijne`. The script writes the windows to `motifs_{training,benchmark}.tsv` and `.fasta` and draws the logos from them.

## 4. Taxonomy

![Training taxonomy](plots/taxonomic_classification_training.png)
![Benchmark taxonomy](plots/taxonomic_classification_benchmark.png)

*Kingdom (left) and the 8 most frequent species (right), as % of each class, so the small positive class can be compared with the negatives.*

Positives and negatives together:

| Kingdom | Training | Benchmark |
|---|---|---|
| Metazoa | 55.7 % | 54.7 % |
| Fungi | 25.6 % | 25.7 % |
| Viridiplantae | 16.7 % | 17.0 % |
| Other | 2.0 % | 2.6 % |

Five model organisms make up about three quarters of the data: *Homo sapiens* (27 %), *Saccharomyces cerevisiae* (16 %), *Arabidopsis thaliana* (12.5–13 %), *Mus musculus* (11.5–12 %) and *Schizosaccharomyces pombe* (7 %).

The two classes differ, though. **77–80 % of the positives are Metazoa** and only about 9 % Fungi, while the negatives are 52–53 % Metazoa and 28 % Fungi. The model yeasts and *Arabidopsis* are almost only negatives: *S. cerevisiae* is 17–18 % of the negatives but 2–3 % of the positives, *A. thaliana* 14 % vs 1–2 %, and *S. pombe* 8 % vs at most 1 %. The positives are spread over many more species: half of them belong to species outside the top 8, against 11 % of the negatives. A model could therefore partly learn kingdom-specific composition instead of the signal peptide itself, so the per-kingdom error rates in `06_comparison` are worth checking.

## 5. Protein length

![Protein length](plots/protein_length_comparison.png)

*Same 50-residue bins for both classes, % within each class; dashed lines = medians. Proteins longer than 2,000 residues (1.4–2.5 % of a class) are counted but not drawn.*

Proteins with a signal peptide are shorter than the negatives (median 264 vs 429 residues in training; 306 vs 410 in benchmark). Many secreted proteins are small (hormones, toxins, inhibitors), which gives the positives their peak below 200 residues. Length is not used as a model feature, since all models look only at the N-terminus.

## 6. N-terminal hydrophobicity

![Hydrophobicity profile](plots/hydrophobicity_profile.png)

*Kyte–Doolittle hydropathy (window 5) along the first 40 residues of the training proteins; line = mean, band = interquartile range.*

Signal peptides have a sharp, well-aligned hydrophobic peak at residues 8–15 (mean up to 2.2): the h-region. Negatives without an N-terminal TM helix stay hydrophilic (mean about −0.5). Negatives with an N-terminal TM helix have a nearly flat mean, because their helices start at different positions within the first 90 residues. From residue 10 onwards, however, their upper quartile stays at about +1 to +1.5, so many of them have a hydrophobic stretch as strong as an h-region. This is why hydrophobicity alone cannot separate SPs from TM proteins (see the TM false positives in `04`–`06`), and why the SVM also uses the *position* of the hydrophobic maximum.

## Output (`plots/`)
| File | Content |
|---|---|
| `signal_peptide_graph.png` | SP length distributions |
| `comparative_aa_for_sp.png` | SP composition vs SwissProt |
| `logo_training.png`, `logo_benchmark.png` | cleavage-site sequence logos (WebLogo 3) |
| `motifs_training.tsv/.fasta`, `motifs_benchmark.tsv/.fasta` | the −13…+2 windows used for the logos |
| `taxonomic_classification_{training,benchmark}.png` | kingdom and species composition, positives vs negatives |
| `protein_length_comparison.png` | protein length by class |
| `hydrophobicity_profile.png` | N-terminal hydropathy of positives and negatives |

> **Revision note.** The figures were redrawn to match the course slides. The logos had been drawn from motif files of an earlier download; they are now generated by the script with WebLogo 3. After the data were downloaded again on 20 October 2026, the logos were not regenerated with the other figures (they still showed 880 / 220 sequences); every figure is now redrawn from the current split (880 / 221). The protein-length histogram used different bin widths for each class, which made the negatives look several times more frequent; both classes now share the same bins. The SP-length histogram now has one bar per length, since the previous non-integer bin widths (1.7 and 2.3 residues) produced spikes. The taxonomy figures now separate positives and negatives. The composition plot is in % and grouped by residue type.

**Next:** [`04_von_heijne`](../04_von_heijne) builds the first classifier.
