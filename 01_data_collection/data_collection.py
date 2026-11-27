
import re
import json
import requests
from urllib.parse import urlencode
from requests.adapters import HTTPAdapter, Retry

# ---------------------------------------------------------------------------
# UniProtKB queries (Practical session I, part A)
#
# Both sets share the common criteria: reviewed Swiss-Prot entries, not a
# fragment, eukaryotic (taxonomy 2759), at least 40 residues, and protein
# existence "evidence at protein level" (existence:1).
#
# The queries are written out in full rather than pasted as pre-encoded URLs,
# so that the operator precedence is visible: every filter is ANDed, and the
# six subcellular-location codes form a single parenthesised OR group.
# ---------------------------------------------------------------------------

COMMON = ("(reviewed:true) AND (fragment:false) AND (taxonomy_id:2759) "
          "AND (length:[40 TO *]) AND (existence:1)")

# Experimental localisation in a compartment unrelated to the secretory pathway:
# cytosol, nucleus, mitochondrion, plastid, peroxisome, cell membrane.
NON_SP_LOCATIONS = ["SL-0091", "SL-0191", "SL-0173", "SL-0204", "SL-0209", "SL-0039"]
LOCATION_GROUP = "(" + " OR ".join(f"(cc_scl_term_exp:{t})" for t in NON_SP_LOCATIONS) + ")"

# Positives: an experimentally supported signal peptide.
QUERY_POSITIVE = f"{COMMON} AND (ft_signal_exp:*)"
# Negatives: no signal peptide at any evidence level, and an experimentally
# supported location in one of the compartments above.
QUERY_NEGATIVE = f"{COMMON} AND NOT (ft_signal:*) AND {LOCATION_GROUP}"


def search_url(query, size=500):
    return ("https://rest.uniprot.org/uniprotkb/search?"
            + urlencode({"format": "json", "query": query, "size": size}))


url_positive = search_url(QUERY_POSITIVE)
url_negative = search_url(QUERY_NEGATIVE)
column_positive =["Accession", "Organism", "Kingdom", "Length", "SP cleavage"]
column_negative =["Accession", "Organism", "Kingdom", "Length", "N-term TM"]

kingdoms = ["Metazoa", "Viridiplantae", "Fungi"]

next_link_re = re.compile(r'<(.+)>; rel="next"')

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.25, status_forcelist=[500, 502, 503, 504])))

def iter_entries(url):
    while url:
        resp = session.get(url)
        resp.raise_for_status()
        yield from resp.json()["results"]
        match = next_link_re.search(resp.headers.get("Link", ""))
        url = match.group(1) if match else None



def get_kingdom(entry):
    lineage = entry["organism"]["lineage"]
    return next((k for k in kingdoms if k in lineage), "Other")


NOT_CLEAVED_RE = re.compile(r"not cleaved", re.IGNORECASE)


def signal_feature(entry):
    """The signal-peptide feature of an entry, wherever it sits in the feature list.

    Looking it up by type rather than assuming features[0] matters: UniProt does
    not guarantee an order, and some entries list Chain before Signal.
    """
    for feat in entry.get("features") or []:
        if feat["type"] == "Signal":
            return feat
    return None


def signal_cleavage_site(entry, min_length=14):
    """Last residue of the signal peptide, or None when the entry fails the
    course criteria (02a, slide 32): no signal peptide, an uncleaved signal
    sequence, an unknown ("?") cleavage site, or an SP shorter than min_length.

    A description is only disqualifying when it says the signal is not cleaved.
    Descriptions that merely record an alternative site ("Or 23 in some
    molecules", "Or 17") are kept: the cleavage site of those entries is known.
    """
    feat = signal_feature(entry)
    if feat is None:
        return None
    if NOT_CLEAVED_RE.search(feat.get("description") or ""):
        return None
    end = feat["location"]["end"].get("value")   # None when the cleavage site is unknown ("?")
    if end is None or end < min_length:
        return None
    return end

def has_nterm_transmembrane(entry, window=90):
    for feat in entry.get("features", []):
        if (feat["type"]== "Transmembrane") and "Helical" in feat.get("description", "") and feat["location"]["start"]["value"] <= window:
            return True
    return False


def write_dataset(entries, columns, row_fn, tsv_path, fasta_path):
    total = kept = 0
    with open(tsv_path, "w") as tsv, open(fasta_path, "w") as fasta:
        tsv.write("\t".join(columns) + "\n")
        for entry in entries:
            total += 1
            row = row_fn(entry)
            if row is None:
                continue
            kept += 1
            tsv.write("\t".join(str(v) for v in row)+ "\n")
            fasta.write(f">{entry['primaryAccession']}\n{entry['sequence']['value']}\n")
    print(f" Total :{total} | Kept:{kept}")
    return total, kept




def positive_row(entry):
    cleavage = signal_cleavage_site(entry)
    if cleavage is None:
        return None
    return (
        entry["primaryAccession"],
        entry["organism"]["scientificName"],
        get_kingdom(entry),
        entry["sequence"]["length"],
        cleavage,
    )

def negative_row(entry):
    return (entry["primaryAccession"], entry["organism"]["scientificName"], get_kingdom(entry), entry["sequence"]["length"], has_nterm_transmembrane(entry))



if __name__ == "__main__":
    print("Positive entries:")
    write_dataset(iter_entries(url_positive), column_positive, positive_row,
                  "positive.tsv", "positive.fasta")

    print("\nNegative entries:")
    write_dataset(iter_entries(url_negative), column_negative, negative_row,
                  "negative.tsv", "negative.fasta")
