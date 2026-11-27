# 02 – Data preparation

This step removes redundancy from the two sets, then splits the remaining proteins into a **training set (80 %)**, divided into 5 cross-validation folds, and a held-out **benchmark set (20 %)**.

## 1. Redundancy reduction (MMseqs2)
Each set is clustered separately with MMseqs2 so that similar sequences cannot end up in both training and benchmark. One representative per cluster is kept.

```
mmseqs easy-cluster ../01_data_collection/positives/positive.fasta \
    positive_cluster/cluster-results tmp \
    --min-seq-id 0.3 -c 0.4 --cov-mode 0 --cluster-mode 1
grep ">" positive_cluster/cluster-results_rep_seq.fasta | tr -d ">" > positive_cluster/rep_positive.ids
```
(the same for the negatives, into `negative_cluster/`). These are the settings of the course slides: ≥ 30 % identity, ≥ 40 % coverage of both sequences (`--cov-mode 0`), connected-component clustering (`--cluster-mode 1`).

| Set | Proteins | Clusters (representatives kept) |
|---|---|---|
| Positives | 2,956 | 1,101 |
| Negatives | 20,974 | 9,082 |

## 2. Train/benchmark split (`prepare_datasets.py`)
```
python 02_data_preparation/prepare_datasets.py
```
For each set the script:
1. writes the rows of the MMseqs2 cluster table whose representative is in `rep_*.ids` (exact accession match) to `pos_cluster_results.tsv` / `neg_cluster_results.tsv`;
2. joins the representative IDs with their metadata from `01_data_collection` (organism, kingdom, length, cleavage site or N-terminal TM flag);
3. splits them randomly 80 / 20 into training and benchmark (`train_test_split`, `random_state = 42`);
4. assigns the (already shuffled) training proteins to folds 1–5 in rotation, so the folds are equal in size and every fold keeps the positive/negative ratio. The slides number the subsets 0–4; here they are 1–5.

## Output (`cross_validation/`)
| File | Proteins | Notes |
|---|---|---|
| `pos_train.tsv` | 880 | 176 per fold |
| `neg_train.tsv` | 7,265 | 1,453 per fold; 742 with an N-terminal TM helix |
| `pos_bench.tsv` | 221 | |
| `neg_bench.tsv` | 1,817 | 188 with an N-terminal TM helix |

Columns: `seq_id`, `class`, `Organism`, `Kingdom`, `Length`, then `SP cleavage` (positives) or `N-term TM` (negatives), and `fold` (training files only).

Positives make up about 11 % of each set (1 positive per 8 negatives), close to the ratio in the full data. The kingdom mix is the same in training and benchmark (see `03_data_analysis`).

## How the data are used

![Data split diagram](data_split_diagram.png)

*From the collected proteins to the hold-out benchmark, and how each final model uses the training folds. Green = training data, orange = benchmark (used once, for the final test). Drawn by `06_comparison/extra_figures.py`.*

## Other files
| Folder | Content |
|---|---|
| `data_split_diagram.png` | how the training folds, validation fold and benchmark are used (drawn by `06_comparison/extra_figures.py`) |
| `positive_cluster/`, `negative_cluster/` | MMseqs2 output (`cluster-results_cluster.tsv`, `_rep_seq.fasta`, `_all_seqs.fasta`), the representative IDs (`rep_*.ids`) and the filtered cluster tables |

MMseqs2 writes temporary files to the `tmp` folder named in the command; they are not needed after clustering and are not kept in the repository. Re-running the clustering with another MMseqs2 version can give a slightly different number of clusters (version 15 gives 1,103 positive clusters, 1,101 of them with the same representatives), which is why the representative lists are stored here.

> **Revision note.** The data were downloaded again on 20 October 2026 (see `01_data_collection`), which gave 2,956 positives and 1,101 positive clusters instead of 2,953 and 1,100. With one more representative, the random split is completely different from the earlier one, so every model and figure in `03`–`06` was rerun on these files. The cluster filter now matches accessions exactly instead of by substring; its output is unchanged.

**Next:** [`03_data_analysis`](../03_data_analysis) describes the datasets.
