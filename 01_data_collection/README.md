# 01 – Data collection

`data_collection.py` downloads the positive (signal peptide) and negative (no signal peptide) sets of eukaryotic proteins from the UniProtKB REST API and writes one TSV of metadata and one FASTA of sequences for each.

```
cd 01_data_collection
python data_collection.py          # writes all four files to the current directory
mv positive.* positives/ && mv negative.* negatives/
```
Requires `requests`. The script follows UniProt's paginated `Link: rel="next"` headers (500 entries per page) and retries failed requests up to 5 times.

## Queries
Both sets are restricted to **reviewed (SwissProt), non-fragment, eukaryotic (taxonomy 2759) proteins of at least 40 residues**.

| Set | Extra conditions |
|---|---|
| Positives | protein-level evidence (`existence:1`) and an experimentally supported signal peptide (`ft_signal_exp`) |
| Negatives | protein-level evidence (`existence:1`), **no** signal peptide annotation, and an experimentally supported subcellular location in the cytosol, nucleus, mitochondrion, plastid, peroxisome or cell membrane (`SL-0091`, `SL-0191`, `SL-0173`, `SL-0204`, `SL-0209`, `SL-0039`) |

## Filters applied in the script
- **Positives:** the signal-peptide feature is looked up by its type, because UniProt does not always list it first. An entry is skipped when that signal sequence is described as "Not cleaved", when its cleavage site is unknown ("?"), or when the signal peptide is shorter than **14 residues**. Other descriptions only record an alternative cleavage site (e.g. "Or 23 in some molecules"); those entries are kept, since their cleavage site is known.
- **Negatives:** all entries are kept. Each is flagged with `N-term TM = True` when it has a helical transmembrane segment starting within the first 90 residues, so that false positives caused by N-terminal TM helices can be analysed later (`04`–`06`).
- **Kingdom:** taken from the organism lineage as Metazoa, Viridiplantae or Fungi; everything else is `Other`.

## Output
| File | Entries | Columns |
|---|---|---|
| `positives/positive.tsv`, `positives/positive.fasta` | 2,956 | `Accession`, `Organism`, `Kingdom`, `Length`, `SP cleavage` (last residue of the signal peptide = SP length) |
| `negatives/negative.tsv`, `negatives/negative.fasta` | 20,974 | `Accession`, `Organism`, `Kingdom`, `Length`, `N-term TM` |

| Kingdom | Positives | Negatives |
|---|---|---|
| Metazoa | 2,440 | 12,634 |
| Viridiplantae | 312 | 4,132 |
| Fungi | 167 | 3,814 |
| Other | 37 | 394 |
| **N-terminal TM helix** | – | 2,531 |

The counts depend on the UniProt release on the day of download; re-running the script later may give slightly different numbers.

> The files in `positives/` and `negatives/` were downloaded on 20 October 2026 with the script as it is now. Signal peptides are 14–83 residues long (median 22); 7 are exactly 14 residues long.
>
> **Revision note.** An earlier version required the signal peptide to be the first feature of the entry and its description to be empty. That also dropped entries whose description only gives an alternative cleavage site, although the slides only ask to remove unknown ("?") and "Not cleaved" sites. With the current filter the positive set has 2,956 entries instead of 2,953; the negatives are unchanged.

**Next:** [`02_data_preparation`](../02_data_preparation) removes redundancy and splits the data.
