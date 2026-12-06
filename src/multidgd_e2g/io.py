"""Reading and writing data, and building candidate peak-gene pairs.

Ways to get data in:
  - read_export reads the export folder, the plain files that the link command uses
    (rna_counts.mtx, atac_counts.mtx, feature lists, barcodes, obs.csv and optionally
    pairs.csv).
  - read_h5ad and read_h5mu load an AnnData or MuData file.
  - build_anndata assembles the AnnData from matrices already in memory.
  - write_export writes that folder from an AnnData (used by the prep command). Seurat
    objects are converted with scripts/seurat_to_export.R instead.

Candidate pairs are peaks within a set distance of a gene's TSS. Supply your own table of
(gene, peak) pairs, or build one with candidate_pairs_by_distance, using tss_from_gtf and
peaks_from_names to get the coordinates.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp


def build_anndata(rna_counts, atac_counts, genes, peaks, barcodes, obs,
                  observable=None, covariate=None):
    """Combine RNA and ATAC counts into the single AnnData that multiDGD expects.

    Parameters
    ----------
    rna_counts, atac_counts : scipy.sparse matrix
        Raw counts, features x cells.
    genes, peaks, barcodes : list of str
        Gene, peak and cell names.
    obs : pandas.DataFrame
        Cell metadata, in the same order as barcodes.
    observable : str or None, optional
        Cell type column. Each cell type gets its own mixture component; without it, all
        cells form one group.
    covariate : str or None, optional
        Sample or batch column, copied to covariate_sample so multiDGD can correct for it.

    Returns
    -------
    anndata.AnnData
        Cells x (genes, then peaks), with var["modality"] set to GEX or ATAC.
    """
    import anndata as ad
    X = sp.hstack([rna_counts.T.tocsr(), atac_counts.T.tocsr()]).tocsr()
    var = pd.DataFrame(index=list(genes) + list(peaks))
    var["modality"] = ["GEX"] * len(genes) + ["ATAC"] * len(peaks)
    var["feature_types"] = var["modality"]
    obs = obs.copy()
    obs.index = list(barcodes)
    if observable is not None and observable in obs.columns:
        obs["observable"] = obs[observable].astype(str)
    elif "observable" not in obs.columns:
        obs["observable"] = "cells"
    if covariate is not None and covariate in obs.columns:
        obs["covariate_sample"] = obs[covariate].astype(str)
    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    adata.var_names_make_unique()
    return adata


def read_export(in_dir):
    """Read the export folder that the link command uses.

    Parameters
    ----------
    in_dir : str
        Folder with rna_counts.mtx, atac_counts.mtx, rna_features.txt, atac_features.txt,
        barcodes.txt, obs.csv and, optionally, pairs.csv.

    Returns
    -------
    tuple
        (adata, genes, peaks, pairs). pairs is None when pairs.csv is missing.
    """
    import anndata as ad
    rna = scipy.io.mmread(os.path.join(in_dir, "rna_counts.mtx")).tocsr()    # genes x cells
    atac = scipy.io.mmread(os.path.join(in_dir, "atac_counts.mtx")).tocsr()  # peaks x cells
    genes = pd.read_csv(os.path.join(in_dir, "rna_features.txt"), header=None)[0].astype(str).tolist()
    peaks = pd.read_csv(os.path.join(in_dir, "atac_features.txt"), header=None)[0].astype(str).tolist()
    barcodes = pd.read_csv(os.path.join(in_dir, "barcodes.txt"), header=None)[0].astype(str).tolist()
    obs = pd.read_csv(os.path.join(in_dir, "obs.csv"))
    X = sp.hstack([rna.T, atac.T]).tocsr()
    var = pd.DataFrame(index=genes + peaks)
    var["modality"] = ["GEX"] * len(genes) + ["ATAC"] * len(peaks)
    var["feature_types"] = var["modality"]
    obs.index = barcodes
    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    adata.var_names_make_unique()
    pairs_path = os.path.join(in_dir, "pairs.csv")
    pairs = pd.read_csv(pairs_path) if os.path.exists(pairs_path) else None
    return adata, genes, peaks, pairs


def assign_train_val_split(adata, train_fraction=0.8, seed=0, observable="observable"):
    """Mark each cell as train or validation in adata.obs["train_val_test"].

    multiDGD needs a validation set (its batch correction fails without one), so the split
    is made here. No cells are marked as test, so the later predict step learns a
    representation for every cell.

    Parameters
    ----------
    adata : anndata.AnnData
        Data to label; changed in place.
    train_fraction : float, optional
        Share of cells marked train; the rest are validation (default 0.8).
    seed : int, optional
        Random seed for the split (default 0).
    observable : str, optional
        Cell type column. The split keeps cell type proportions when every type has at
        least two cells (default "observable").

    Returns
    -------
    anndata.AnnData
        The same object, with the new column added.
    """
    from sklearn.model_selection import train_test_split
    n = adata.n_obs
    strat = None
    if observable in adata.obs.columns:
        vc = adata.obs[observable].astype(str).value_counts()
        if vc.min() >= 2 and vc.size > 1:
            strat = adata.obs[observable].astype(str).values
    _, va = train_test_split(np.arange(n), test_size=1.0 - train_fraction,
                             random_state=seed, stratify=strat)
    lab = np.array(["train"] * n, dtype=object)
    lab[va] = "validation"
    adata.obs["train_val_test"] = lab
    return adata


def candidate_pairs_by_distance(gene_tss, peaks, distance=250_000):
    """Pair each gene with every peak whose center lies within distance of its TSS.

    The peak center is c = floor((start + end) / 2), and a pair (gene, peak) is kept when
    tss - distance <= c <= tss + distance, both ends inclusive.

    Parameters
    ----------
    gene_tss : pandas.DataFrame
        Columns gene, chr and tss.
    peaks : pandas.DataFrame
        Columns peak, chr, start and end, with peak ids like chr1-100-200.
    distance : int, optional
        Maximum distance from the TSS on either side, in base pairs (default 250,000).

    Returns
    -------
    pandas.DataFrame
        Candidate pairs, with columns gene and peak.
    """
    pk = peaks.copy()
    pk["center"] = (pk["start"].astype(int) + pk["end"].astype(int)) // 2
    out_g, out_p = [], []
    for chrom, gsub in gene_tss.groupby("chr"):
        psub = pk[pk["chr"] == chrom].sort_values("center")
        if psub.empty:
            continue
        centers = psub["center"].to_numpy()
        pids = psub["peak"].to_numpy()
        for gene, tss in zip(gsub["gene"].to_numpy(), gsub["tss"].to_numpy()):
            lo = np.searchsorted(centers, tss - distance, side="left")
            hi = np.searchsorted(centers, tss + distance, side="right")
            if hi > lo:
                out_p.extend(pids[lo:hi].tolist())
                out_g.extend([gene] * (hi - lo))
    return pd.DataFrame({"gene": out_g, "peak": out_p})


_GEX = {"GEX", "gex", "RNA", "rna", "Gene Expression", "gene expression", "expression"}
_ATAC = {"ATAC", "atac", "Peaks", "peaks", "accessibility"}


def _normalize_modality(adata):
    """Make sure adata.var has a modality column with the values GEX and ATAC.

    Reads the modality or feature_types column and maps common alternative labels, such as
    RNA or Peaks.

    Parameters
    ----------
    adata : anndata.AnnData
        Data whose var table is updated in place.

    Returns
    -------
    anndata.AnnData
        The same object.

    Raises
    ------
    ValueError
        If there is no modality column, or a label cannot be mapped to GEX or ATAC.
    """
    col = "modality" if "modality" in adata.var else ("feature_types" if "feature_types" in adata.var else None)
    if col is None:
        raise ValueError("AnnData var needs a 'modality' or 'feature_types' column (GEX/ATAC).")
    m = adata.var[col].astype(str).map(lambda v: "GEX" if v in _GEX else ("ATAC" if v in _ATAC else v))
    if not set(m.unique()) <= {"GEX", "ATAC"}:
        raise ValueError(f"Unrecognized modality labels: {sorted(set(m.unique()) - {'GEX','ATAC'})}")
    adata.var["modality"] = m.values
    return adata


def read_h5ad(path):
    """Read a combined RNA and ATAC AnnData file (.h5ad).

    Parameters
    ----------
    path : str
        Path to the file. Its var table needs a modality or feature_types column.

    Returns
    -------
    anndata.AnnData
        The data, with modality labels standardized to GEX and ATAC.
    """
    import anndata as ad
    return _normalize_modality(ad.read_h5ad(path))


def read_h5mu(path, rna="rna", atac="atac"):
    """Read a MuData file (.h5mu) and combine its RNA and ATAC parts into one AnnData.

    Parameters
    ----------
    path : str
        Path to the file.
    rna, atac : str, optional
        Names of the RNA and ATAC modalities in the file (defaults "rna" and "atac").

    Returns
    -------
    anndata.AnnData
        Cells x (genes, then peaks), with var["modality"] set.
    """
    import anndata as ad
    import mudata
    md = mudata.read(path)
    rna_ad, atac_ad = md.mod[rna], md.mod[atac]
    X = sp.hstack([rna_ad.X.tocsr(), atac_ad.X.tocsr()]).tocsr()
    var = pd.DataFrame(index=list(rna_ad.var_names) + list(atac_ad.var_names))
    var["modality"] = ["GEX"] * rna_ad.n_vars + ["ATAC"] * atac_ad.n_vars
    var["feature_types"] = var["modality"]
    adata = ad.AnnData(X=X.astype(np.float32), obs=md.obs.copy(), var=var)
    adata.var_names_make_unique()
    return adata


def write_export(adata, out_dir, pairs=None, observable="observable", covariate=None):
    """Write the export folder that the link command reads, from an AnnData.

    Expects raw counts in adata.X. Writes the RNA and ATAC counts as Matrix Market files,
    the gene, peak and barcode lists, obs.csv (barcode, cell type and optional batch) and,
    if given, pairs.csv.

    Parameters
    ----------
    adata : anndata.AnnData
        Combined RNA and ATAC data with raw counts in X.
    out_dir : str
        Output folder, created if needed.
    pairs : pandas.DataFrame or None, optional
        Candidate pairs (columns gene and peak) to save as pairs.csv.
    observable : str, optional
        Cell type column to export (default "observable").
    covariate : str or None, optional
        Batch column to export as covariate_sample.

    Returns
    -------
    str
        The output folder.
    """
    adata = _normalize_modality(adata)
    os.makedirs(out_dir, exist_ok=True)
    gmask = (adata.var["modality"] == "GEX").values
    pmask = (adata.var["modality"] == "ATAC").values
    X = adata.X.tocsr()
    scipy.io.mmwrite(os.path.join(out_dir, "rna_counts.mtx"), X[:, gmask].T.tocoo())    # genes x cells
    scipy.io.mmwrite(os.path.join(out_dir, "atac_counts.mtx"), X[:, pmask].T.tocoo())   # peaks x cells
    genes = adata.var_names[gmask].tolist()
    peaks = adata.var_names[pmask].tolist()
    pd.Series(genes).to_csv(os.path.join(out_dir, "rna_features.txt"), index=False, header=False)
    pd.Series(peaks).to_csv(os.path.join(out_dir, "atac_features.txt"), index=False, header=False)
    pd.Series(adata.obs_names).to_csv(os.path.join(out_dir, "barcodes.txt"), index=False, header=False)
    obs = pd.DataFrame({"barcode": list(adata.obs_names)})
    obs["observable"] = adata.obs[observable].astype(str).values if observable in adata.obs else "cells"
    if covariate is not None and covariate in adata.obs:
        obs["covariate_sample"] = adata.obs[covariate].astype(str).values
    obs.to_csv(os.path.join(out_dir, "obs.csv"), index=False)
    if pairs is not None:
        pairs[["gene", "peak"]].to_csv(os.path.join(out_dir, "pairs.csv"), index=False)
    return out_dir


def peaks_from_names(peak_names):
    """Split peak ids like chr1-100-200 into chromosome, start and end.

    Parameters
    ----------
    peak_names : iterable of str
        Peak ids.

    Returns
    -------
    pandas.DataFrame
        Columns peak, chr, start and end.
    """
    rows = []
    for p in peak_names:
        chrom, start, end = p.rsplit("-", 2)
        rows.append((p, chrom, int(start), int(end)))
    return pd.DataFrame(rows, columns=["peak", "chr", "start", "end"])


def tss_from_gtf(gtf_path):
    """Get each gene's TSS from a GTF file, keeping the first entry for each gene name.

    The TSS is the gene start on the + strand and the gene end on the - strand.

    Parameters
    ----------
    gtf_path : str
        Path to a GTF whose gene lines have a gene_name attribute.

    Returns
    -------
    pandas.DataFrame
        Columns gene, chr and tss.
    """
    import re
    name_re = re.compile(r'gene_name "([^"]+)"')
    seen, rows = set(), []
    with open(gtf_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            m = name_re.search(f[8])
            if not m:
                continue
            gene, chrom, strand = m.group(1), f[0], f[6]
            if gene in seen:
                continue
            seen.add(gene)
            tss = int(f[3]) if strand == "+" else int(f[4])
            rows.append((gene, chrom, tss))
    return pd.DataFrame(rows, columns=["gene", "chr", "tss"])


def build_groups(pairs, gene_row, peak_col, direction, max_silenced=0):
    """Group candidate pairs by the feature that will be silenced.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Candidate pairs, with columns gene and peak.
    gene_row : dict
        Maps each gene to its index among the RNA features.
    peak_col : dict
        Maps each peak to its index among the ATAC features.
    direction : str
        "gene2peak" silences genes and reads peaks; "peak2gene" does the reverse.
    max_silenced : int, optional
        Keep at most this many features to silence; 0 keeps all (default 0).

    Returns
    -------
    tuple
        (groups, silenced_index, resp_index). groups maps each feature to silence to its
        candidate targets; the two index dicts map names to positions within each modality.
    """
    pairs = pairs[pairs["gene"].isin(gene_row) & pairs["peak"].isin(peak_col)].copy()
    if direction == "gene2peak":
        groups = pairs.groupby("gene")["peak"].apply(list).to_dict()
        silenced_index, resp_index = gene_row, peak_col
    else:  # peak2gene
        groups = pairs.groupby("peak")["gene"].apply(list).to_dict()
        silenced_index, resp_index = peak_col, gene_row
    if max_silenced and max_silenced < len(groups):
        keep = list(groups.keys())[:max_silenced]
        groups = {k: groups[k] for k in keep}
    return groups, silenced_index, resp_index
