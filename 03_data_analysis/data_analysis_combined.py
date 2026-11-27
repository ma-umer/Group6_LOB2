#!/usr/bin/env python3
"""
Describe and visualize the positive (signal peptide) / negative datasets, as
required by the course (Practical session I, part C), for the training and the
benchmark set separately:
  - SP length distribution                                   signal_peptide_graph.png
  - protein length distribution, positives vs negatives      protein_length_comparison.png
  - amino-acid composition of SPs vs the SwissProt background comparative_aa_for_sp.png
  - taxonomic classification (kingdom and species level)     taxonomic_classification_{training,benchmark}.png
  - sequence logos of the SP cleavage site [-13, +2]         logo_{training,benchmark}.png (WebLogo 3)
plus the N-terminal hydrophobicity profile of positives and negatives (with and
without an N-terminal TM helix), the data behind the schematic in the SVM slides
("Hydrophobicity: positives vs negatives")                   hydrophobicity_profile.png

The [-13, +2] windows are also written as TSV and FASTA (motifs_*.tsv / .fasta).

Requires: pandas, numpy, matplotlib; weblogo (+ Ghostscript) for the logos
    pip install pandas numpy matplotlib weblogo
If weblogo / Ghostscript are missing, the logos are skipped and the FASTA files
can be uploaded to https://weblogo.berkeley.edu instead.
"""

from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths — adjust to match your project layout
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CROSS_VAL_DIR = BASE_DIR.parent / "02_data_preparation" / "cross_validation"
POSITIVE_FASTA = BASE_DIR.parent / "01_data_collection" / "positives" / "positive.fasta"
NEGATIVE_FASTA = BASE_DIR.parent / "01_data_collection" / "negatives" / "negative.fasta"

OUTPUT_DIR = BASE_DIR / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)

SHOW_PLOTS = False   # True: also open every figure in a window

WINDOW_COLUMN = "SP cleavage"   # last residue of the signal peptide (1-based)
WINDOW_LEFT = 12
WINDOW_RIGHT = 3
LOGO_LABELS = [f"-{i}" for i in range(13, 0, -1)] + ["+1", "+2"]

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

# Residues grouped by property, as in the course slides ("Residue compositions")
AA_GROUPS = [("Apolar", "GAVPLIM"), ("Aromatic", "FWY"),
             ("Polar", "STCNQH"), ("Charged", "DEKR")]
AA_ORDER = [aa for _, group in AA_GROUPS for aa in group]

# UniProtKB/Swiss-Prot amino acid composition (Expasy release statistics), the
# same background used for the PSWM in 04_von_heijne/von_heijne_method.py.
SWISSPROT_COMPOSITION = {
    'A': 0.0825, 'R': 0.0553, 'N': 0.0406, 'D': 0.0545, 'C': 0.0137,
    'Q': 0.0393, 'E': 0.0675, 'G': 0.0707, 'H': 0.0227, 'I': 0.0596,
    'L': 0.0966, 'K': 0.0584, 'M': 0.0242, 'F': 0.0386, 'P': 0.0470,
    'S': 0.0656, 'T': 0.0534, 'W': 0.0108, 'Y': 0.0292, 'V': 0.0687,
}
SWISSPROT_FREQ = [SWISSPROT_COMPOSITION[aa] for aa in AA_LIST]   # same order as AA_LIST

# Colours (colour-blind safe, same hues as the 04-06 figures)
C_TRAIN, C_BENCH, C_SWISS = "#2a78d6", "#eb6834", "#898781"
C_POS, C_NEG = "#2a78d6", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"

SETS = (("training", "Training"), ("benchmark", "Benchmark"))


def finish(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Load & label datasets
# ---------------------------------------------------------------------------

def load_dataset(pos_file, neg_file):
    """Load a positive + negative TSV pair, concatenate, and label by class."""
    pos = pd.read_csv(pos_file, sep="\t")
    neg = pd.read_csv(neg_file, sep="\t")
    df = pd.concat([pos, neg], axis=0)
    df["class"] = df["SP cleavage"].isna().map({True: "Negative", False: "Positive"})
    return pos, neg, df


def load_fasta(fasta_file):
    """Return {header: sequence} (multi-line sequences are joined)."""
    sequences, header, chunks = {}, None, []
    with open(fasta_file) as f:
        for line in f:
            if line.startswith(">"):
                if header is not None:
                    sequences[header] = "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if header is not None:
        sequences[header] = "".join(chunks)
    return sequences


def valid_sp(pos_df):
    """Keep only rows with a valid signal peptide position."""
    return pos_df[pos_df[WINDOW_COLUMN].notnull() & (pos_df[WINDOW_COLUMN] > 0)]


# ---------------------------------------------------------------------------
# 2. SP length distribution
# ---------------------------------------------------------------------------

def plot_sp_length_graph(pos_train, pos_bench, out_dir, xmax=45):
    """One bar per SP length (1-residue bins), % of the set's SPs, with the
    median and the central 50 % marked. Lengths above xmax are counted in the
    panel but not drawn."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (name, df), color in zip(axes, (("Training", pos_train), ("Benchmark", pos_bench)),
                                     (C_TRAIN, C_BENCH)):
        sp = pd.to_numeric(df[WINDOW_COLUMN]).astype(int)
        sp = sp[sp > 0]
        print(f"{name} SP lengths: n={len(sp)}, median={sp.median():g}, "
              f"mean={sp.mean():.1f} ± {sp.std():.1f}, IQR {sp.quantile(.25):g}-{sp.quantile(.75):g}, "
              f"range {sp.min()}-{sp.max()}")
        q1, med, q3 = sp.quantile([.25, .5, .75])
        ax.axvspan(q1 - 0.5, q3 + 0.5, color=color, alpha=0.10, lw=0)
        counts = sp.value_counts().sort_index()
        ax.bar(counts.index, counts / len(sp) * 100, width=0.85, color=color)
        ax.axvline(med, color=INK, lw=1.4, ls="--")
        n_out = int((sp > xmax).sum())
        ax.set_xlim(9.5, xmax + 0.5)
        ax.set_title(f"{name} set (n = {len(sp)})")
        ax.set_xlabel("Signal peptide length (residues)")
        ax.text(0.98, 0.95, f"median = {med:g} aa (dashed line)\n"
                            f"central 50 %: {q1:g}–{q3:g} aa (shaded)\n"
                            f"mean = {sp.mean():.1f} ± {sp.std():.1f} aa\n"
                            f"{n_out} SP{'s' if n_out != 1 else ''} > {xmax} aa not drawn",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED,
                linespacing=1.5)
        ax.grid(axis="y", color="#e1e0d9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of signal peptides")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.25)
    fig.suptitle("Signal peptide length distribution", fontsize=13)
    fig.tight_layout()
    finish(fig, out_dir / "signal_peptide_graph.png")


# ---------------------------------------------------------------------------
# 3. Amino-acid composition
# ---------------------------------------------------------------------------

def aa_freq(df_subset, sequences):
    counts = {aa: 0 for aa in AA_LIST}
    total = 0

    for _, row in df_subset.iterrows():
        sequence = sequences[row["seq_id"]]
        sp_seq = sequence[:int(row[WINDOW_COLUMN])]

        for aa in sp_seq:
            if aa in counts:
                counts[aa] += 1
                total += 1

    freqs = [counts[aa] / total if total > 0 else 0 for aa in AA_LIST]
    return freqs


def plot_aa_composition(train_freq, bench_freq, swissprot_freq, out_dir):
    """Grouped barplot in %, residues ordered by property (apolar, aromatic,
    polar, charged) as in the course slides."""
    idx = [AA_LIST.index(aa) for aa in AA_ORDER]
    series = [("Training SPs", train_freq, C_TRAIN), ("Benchmark SPs", bench_freq, C_BENCH),
              ("SwissProt", swissprot_freq, C_SWISS)]
    x = np.arange(len(AA_ORDER))
    width = 0.27
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (label, freq, color) in enumerate(series):
        ax.bar(x + (i - 1) * width, [freq[j] * 100 for j in idx], width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(AA_ORDER, fontsize=11)
    ax.set_ylabel("Frequency (%)")
    ax.set_title("Amino acid composition of signal peptides vs SwissProt")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e1e0d9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # property groups under the residue labels
    start = 0
    for name, group in AA_GROUPS:
        end = start + len(group) - 1
        ax.annotate("", xy=(start - 0.4, -0.085), xytext=(end + 0.4, -0.085),
                    xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2), annotation_clip=False)
        ax.text((start + end) / 2, -0.15, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10, color=MUTED)
        if start:
            ax.axvline(start - 0.5, color="#e1e0d9", lw=1, zorder=0)
        start = end + 1
    fig.tight_layout()
    finish(fig, out_dir / "comparative_aa_for_sp.png")


# ---------------------------------------------------------------------------
# 4. Cleavage-site motifs and sequence logos
# ---------------------------------------------------------------------------

def extract_motifs(df_subset, sequences):
    """[-13, +2] window around the cleavage site: seq[c-13 : c+2], with c the
    last residue of the SP (1-based). Returns (accession, motif) pairs."""
    motifs = []
    for _, row in df_subset.iterrows():
        cleavage_site = int(row[WINDOW_COLUMN])
        sequence = sequences[row["seq_id"]]

        cleavage_index = cleavage_site - 1
        start = max(0, cleavage_index - WINDOW_LEFT)
        end = cleavage_index + WINDOW_RIGHT
        motif = sequence[start:end].ljust(WINDOW_LEFT + WINDOW_RIGHT, "-")
        motifs.append((row["seq_id"], motif))
    return motifs


def save_motifs(motifs, name, out_dir):
    """TSV (one motif per line) and FASTA (input for WebLogo) of the windows."""
    pd.DataFrame([m for _, m in motifs], columns=["Motif"]).to_csv(
        out_dir / f"motifs_{name}.tsv", sep="\t", index=False)
    with open(out_dir / f"motifs_{name}.fasta", "w") as f:
        for acc, m in motifs:
            f.write(f">{acc}\n{m}\n")
    print(f" Saved {len(motifs)} {name} motifs to {out_dir}/motifs_{name}.tsv/.fasta")


def _default_fonts(opts):
    """Reset WebLogo's fonts to its defaults (used when DejaVu is unavailable)."""
    import weblogo
    default = weblogo.LogoOptions()
    opts.logo_font, opts.text_font, opts.title_font = (
        default.logo_font, default.text_font, default.title_font)
    return opts


def plot_logo(motifs, title, path):
    """Sequence logo with WebLogo 3 (information content in bits, equiprobable
    background, chemistry colours), positions labelled -13 ... -1, +1, +2."""
    try:
        import weblogo
    except ImportError:
        print(f" weblogo not installed - skipped {path.name} (pip install weblogo)")
        return
    fasta = "".join(f">{acc}\n{m}\n" for acc, m in motifs)
    seqs = weblogo.read_seq_data(StringIO(fasta), alphabet=weblogo.seq.unambiguous_protein_alphabet)
    data = weblogo.LogoData.from_seqs(seqs)
    opts = weblogo.LogoOptions()
    opts.logo_title = title
    opts.color_scheme = weblogo.chemistry
    opts.annotate = LOGO_LABELS
    opts.unit_name = "bits"
    opts.yaxis_scale = 2.5   # tallest stacks are about 2 bits (Ala at -1); the default 4.3-bit axis leaves letters tiny
    opts.show_fineprint = False
    opts.stack_width = 30
    opts.stack_aspect_ratio = 4
    opts.resolution = 300
    opts.xaxis_label = "Position relative to the cleavage site"
    # WebLogo's default fonts (Arial) crash some Ghostscript 10 builds on very
    # thin letters; DejaVu fonts avoid it, so they are tried first (and keep all
    # logos in one font); the default fonts are the fallback.
    for fonts in (("DejaVuSans-Bold", "DejaVuSans"), None):
        if fonts:
            opts.logo_font, opts.text_font = fonts
            opts.title_font = fonts[1]
        else:
            opts = _default_fonts(opts)
        try:
            png = weblogo.formatters["png"](data, weblogo.LogoFormat(data, opts))
            break
        except Exception as err:   # Ghostscript missing or font problem
            last_error = str(err).splitlines()[0]
    else:
        print(f" WebLogo could not render {path.name} ({last_error}); "
              "upload the FASTA to weblogo.berkeley.edu instead")
        return
    path.write_bytes(png)
    print(f" Saved sequence logo {path.name}")


# ---------------------------------------------------------------------------
# 5. Taxonomy
# ---------------------------------------------------------------------------

def short_species(name):
    """'Saccharomyces cerevisiae (strain ATCC 204508 / S288c)' -> 'Saccharomyces cerevisiae'."""
    return str(name).split(" (")[0]


def plot_taxonomy(df, set_name, path, top=8):
    """Kingdom and species composition, positives and negatives separately
    (% within each class). Species: the `top` most frequent of the set."""
    df = df.assign(Species=df["Organism"].map(short_species))
    kingdoms = ["Metazoa", "Fungi", "Viridiplantae", "Other"]
    species = df["Species"].value_counts().head(top).index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})
    width = 0.38
    for i, (cls, color) in enumerate((("Positive", C_POS), ("Negative", C_NEG))):
        sub = df[df["class"] == cls]
        k = sub["Kingdom"].value_counts(normalize=True).reindex(kingdoms, fill_value=0) * 100
        bars = axes[0].bar(np.arange(len(kingdoms)) + (i - 0.5) * width, k, width, color=color,
                           label=f"{cls}s (n = {len(sub):,})")
        axes[0].bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        s = sub["Species"].value_counts(normalize=True) * 100
        vals = list(s.reindex(species, fill_value=0)) + [100 - s.reindex(species, fill_value=0).sum()]
        y = np.arange(len(species) + 1)
        bars = axes[1].barh(y + (i - 0.5) * width, vals, width, color=color, label=f"{cls}s")
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    axes[0].set_xticks(np.arange(len(kingdoms)), ["Metazoa", "Fungi", "Plants\n(Viridiplantae)", "Other"])
    axes[0].set_ylabel("% of the class")
    axes[0].set_title("Kingdom")
    axes[0].legend(frameon=False)
    axes[1].set_yticks(np.arange(len(species) + 1), [f"$\\it{{{s.replace(' ', '~')}}}$" for s in species]
                       + ["Other species"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("% of the class")
    axes[1].set_title(f"Species (the {top} most frequent)")
    axes[1].legend(frameon=False, loc="center right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y" if ax is axes[0] else "x", color="#e1e0d9")
        ax.set_axisbelow(True)
    fig.suptitle(f"{set_name} set: taxonomic classification "
                 f"({len(df):,} proteins)", fontsize=13)
    fig.tight_layout()
    finish(fig, path)

    k_all = df["Kingdom"].value_counts(normalize=True) * 100
    print(f"{set_name} kingdoms (all): " + ", ".join(f"{k} {v:.1f}%" for k, v in k_all.items()))
    for cls in ("Positive", "Negative"):
        k = df.loc[df["class"] == cls, "Kingdom"].value_counts(normalize=True) * 100
        print(f"  {cls}: " + ", ".join(f"{a} {b:.1f}%" for a, b in k.items()))
    s_all = df["Species"].value_counts(normalize=True).head(5) * 100
    print("  top species (all): " + ", ".join(f"{a} {b:.1f}%" for a, b in s_all.items()))


# ---------------------------------------------------------------------------
# 6. Protein length distributions
# ---------------------------------------------------------------------------

def plot_protein_length_comparison(train_df, bench_df, out_dir, xmax=2000, binwidth=50):
    """Positives vs negatives with the SAME bins for both classes (% within
    class), medians marked. Proteins longer than xmax are counted, not drawn."""
    bins = np.arange(0, xmax + binwidth, binwidth)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (name, df) in zip(axes, (("Training", train_df), ("Benchmark", bench_df))):
        notes = []
        for cls, color in (("Negative", C_NEG), ("Positive", C_POS)):
            L = df.loc[df["class"] == cls, "Length"]
            w = np.full(len(L), 100 / len(L))
            ax.hist(L.clip(upper=xmax + binwidth), bins=bins, weights=w, color=color, alpha=0.45,
                    label=f"{cls}s (n = {len(L):,})")
            ax.hist(L.clip(upper=xmax + binwidth), bins=bins, weights=w, histtype="step",
                    color=color, lw=1.4)
            ax.axvline(L.median(), color=color, ls="--", lw=1.6)
            notes.append(f"{cls.lower()}s: median {L.median():g} aa, "
                         f"{(L > xmax).mean() * 100:.1f} % > {xmax} aa")
            print(f"{name} {cls.lower()} lengths: median {L.median():g}, mean {L.mean():.0f}, "
                  f"max {L.max()}, >{xmax}: {(L > xmax).mean() * 100:.1f}%")
        ax.text(0.98, 0.70, "\n".join(notes[::-1]) + "\n(dashed lines = medians)",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED)
        ax.set_xlim(0, xmax)
        ax.set_title(f"{name} set")
        ax.set_xlabel("Protein length (residues)")
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#e1e0d9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"% of the class ({binwidth}-residue bins)")
    fig.suptitle("Protein length: positives vs negatives", fontsize=13)
    fig.tight_layout()
    finish(fig, out_dir / "protein_length_comparison.png")


# ---------------------------------------------------------------------------
# 7. N-terminal hydrophobicity profile
# ---------------------------------------------------------------------------

KD_SCALE = {  # Kyte & Doolittle hydropathy
    'R': -4.5, 'K': -3.9, 'N': -3.5, 'D': -3.5, 'Q': -3.5, 'E': -3.5, 'H': -3.2,
    'P': -1.6, 'Y': -1.3, 'W': -0.9, 'S': -0.8, 'T': -0.7, 'G': -0.4, 'A': 1.8,
    'M': 1.9, 'C': 2.5, 'F': 2.8, 'L': 3.8, 'V': 4.2, 'I': 4.5}


def kd_profile(seq, length=40, window=5):
    """Kyte-Doolittle profile of the first `length` residues, window average
    centred on each residue (positions 1..length; shorter windows at the ends)."""
    vals = np.array([KD_SCALE.get(aa, 0.0) for aa in seq[:length]])
    half = window // 2
    return np.array([vals[max(0, i - half):i + half + 1].mean() for i in range(len(vals))])


def plot_hydrophobicity_profile(df, pos_seqs, neg_seqs, out_dir, length=40, window=5):
    """Mean KD profile (± interquartile range) along the first 40 residues of the
    training proteins: positives, negatives with an N-terminal TM helix, and the
    other negatives."""
    is_tm = df["N-term TM"].astype(str).str.lower().isin(["true", "1"])
    groups = [("Positives (SP)", df[df["class"] == "Positive"], pos_seqs, C_POS),
              ("Negatives with N-terminal TM", df[(df["class"] == "Negative") & is_tm], neg_seqs, INK),
              ("Other negatives", df[(df["class"] == "Negative") & ~is_tm], neg_seqs, C_NEG)]
    x = np.arange(1, length + 1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for label, sub, seqs, color in groups:
        prof = np.array([kd_profile(seqs[a], length, window) for a in sub["seq_id"]
                         if len(seqs[a]) >= length])
        q1, q3 = np.percentile(prof, [25, 75], axis=0)
        ax.fill_between(x, q1, q3, color=color, alpha=0.12, lw=0)
        ax.plot(x, prof.mean(axis=0), color=color, lw=2.2, label=f"{label} (n = {len(prof):,})")
        peak = prof.mean(axis=0)
        print(f"KD profile {label}: max of mean {peak.max():.2f} at residue {int(np.argmax(peak)) + 1}")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(1, length)
    ax.set_xlabel(f"Residue position (first {length})")
    ax.set_ylabel(f"Hydropathy (Kyte–Doolittle, window {window})")
    ax.set_title("N-terminal hydrophobicity, training set (line = mean, band = interquartile range)",
                 fontsize=11)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#e1e0d9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    finish(fig, out_dir / "hydrophobicity_profile.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # 1. Load and label
    pos_train, neg_train, train_df = load_dataset(
        CROSS_VAL_DIR / "pos_train.tsv", CROSS_VAL_DIR / "neg_train.tsv"
    )
    pos_bench, neg_bench, bench_df = load_dataset(
        CROSS_VAL_DIR / "pos_bench.tsv", CROSS_VAL_DIR / "neg_bench.tsv"
    )
    sequences = load_fasta(POSITIVE_FASTA)

    # Only positives with a valid SP position are used for SP-based analyses
    sp_train = valid_sp(pos_train)
    sp_bench = valid_sp(pos_bench)

    # 2. SP length distribution
    plot_sp_length_graph(pos_train, pos_bench, OUTPUT_DIR)

    # 3. Amino-acid composition of SPs
    train_freq = aa_freq(sp_train, sequences)
    bench_freq = aa_freq(sp_bench, sequences)
    plot_aa_composition(train_freq, bench_freq, SWISSPROT_FREQ, OUTPUT_DIR)

    # 4. Cleavage-site motifs and logos
    for (name, label), sp in zip(SETS, (sp_train, sp_bench)):
        motifs = extract_motifs(sp, sequences)
        save_motifs(motifs, name, OUTPUT_DIR)
        plot_logo(motifs, f"SP cleavage site [-13, +2], {label.lower()} set (n = {len(motifs)})",
                  OUTPUT_DIR / f"logo_{name}.png")

    # 5. Taxonomy
    plot_taxonomy(train_df, "Training", OUTPUT_DIR / "taxonomic_classification_training.png")
    plot_taxonomy(bench_df, "Benchmark", OUTPUT_DIR / "taxonomic_classification_benchmark.png")

    # 6. Protein length distributions
    plot_protein_length_comparison(train_df, bench_df, OUTPUT_DIR)

    # 7. N-terminal hydrophobicity profile (training set)
    plot_hydrophobicity_profile(train_df, sequences, load_fasta(NEGATIVE_FASTA), OUTPUT_DIR)


if __name__ == "__main__":
    main()
