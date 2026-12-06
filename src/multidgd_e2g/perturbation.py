"""In-silico perturbation of a trained multiDGD model.

Notation. For a silenced feature f (a gene for gene2peak, a peak for peak2gene), x_i is cell
i's count vector in f's modality, z_i its learned representation, and s(z_i) the decoder's
softmax output for the response modality, so s_j(z_i) is the predicted share of response
feature j in cell i (expected count = library size x share). If the model has a
batch-correction representation, it is concatenated to z_i and held fixed throughout.

Silencing f sets x_if = 0 and updates the representations with Adam (lr 1e-2, weight decay
1e-4, betas 0.5 and 0.7; one step by default, set by the steps argument) on multiDGD's
reconstruction loss for feature f, summed over cells. With z_i' the updated representations and C_f = {i : x_if > 0} the cells
where f was detected, the delta for response feature j is

    delta_j = (1 / |C_f|) * sum_{i in C_f} [ s_j(z_i') - s_j(z_i) ].

The baseline share p0_j = (1 / n) * sum_i s_j(z_i) is also returned; the scoring step uses it
to match backgrounds on accessibility.

Cells are processed in batches of cell_batch, and this is exact rather than approximate. The
decoder acts on each cell independently (no batch normalization or other cross-cell
operation), so s(z_i) does not depend on which cells share its batch. The loss is a sum over
cells in which z_i appears only in its own term, so gradients accumulated over all batches
before a single optimizer step equal the full-batch gradient. And delta_j is a sum over
batches divided by |C_f|. Batched and whole-matrix runs therefore differ only in float32
summation order (about 1e-6 on the z-scores). Peak GPU memory is roughly
2 x cell_batch x n_features x 4 bytes (one perturbed and one baseline decode per batch),
independent of the number of cells; the count matrix itself stays on the CPU.

The deltas do not depend on the scoring step, so they are cached and can be rescored under
a different background without rerunning the perturbation.
"""
from __future__ import annotations

import time

import numpy as np
import torch


def compute_deltas(adapter, groups, silenced_index, resp_index, direction,
                   steps=1, min_cells=3, cell_batch=8192, log=print):
    """Silence each candidate feature in turn and return delta_j for every response feature j.

    Row k of D is the delta vector for the k-th kept feature f, with
    delta_j = (1 / |C_f|) * sum_{i in C_f} [ s_j(z_i') - s_j(z_i) ] as defined in the module
    docstring. Deltas are computed for all response features, not only the candidates, so the
    scoring step can draw background features from the same row.

    Parameters
    ----------
    adapter : MultiDGDAdapter
        Trained model with per-cell representations already learned.
    groups : dict
        Candidate targets for each feature to silence.
    silenced_index : dict
        Maps each feature to silence to its index within its own modality.
    resp_index : dict
        Maps each response feature to its index within the response modality.
    direction : str
        "gene2peak" silences genes and reads peaks; "peak2gene" silences peaks and reads
        genes.
    steps : int, optional
        Adam steps on the representations after silencing (default 1, as in multiDGD).
    min_cells : int, optional
        Skip features with |C_f| below this, i.e. detected in fewer cells (default 3).
    cell_batch : int, optional
        Number of cells decoded at a time. Larger is faster but uses more GPU memory; the
        result is the same either way (default 8192).
    log : callable, optional
        Function used for progress messages (default print).

    Returns
    -------
    D : numpy.ndarray
        float32, shape (n_kept, n_response); D[k, j] = delta_j for the k-th kept feature.
    kept : list
        Silenced features in the row order of D; features with |C_f| < min_cells are dropped.
    p0 : numpy.ndarray
        float32, shape (n_response,); p0_j = (1 / n) * sum_i s_j(z_i), the baseline share.
    resp_names : list
        Response feature names in the column order of D, used to check that a cache still
        matches.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    silence_mod = 0 if direction == "gene2peak" else 1
    resp_mod = 1 - silence_mod
    switch = adapter.modality_switch

    x_cpu = adapter.counts                        # stays on the CPU
    n = x_cpu.shape[0]
    sil_lo, sil_hi = (0, switch) if silence_mod == 0 else (switch, x_cpu.shape[1])

    lib = adapter.library.to(device)              # small enough to keep on the GPU
    rep = adapter.test_rep
    has_corr = adapter.has_correction
    corr_z = adapter.correction_z                 # batch-correction latent, held fixed
    z0 = rep.z.detach().clone()                   # baseline latent, restored after each feature

    def chunks():
        """Yield (start, stop) row ranges of at most cell_batch cells."""
        for lo in range(0, n, cell_batch):
            yield lo, min(lo + cell_batch, n)

    # p0_j = (1 / n) * sum_i s_j(z_i), accumulated batch by batch.
    with torch.no_grad():
        n_resp = adapter.decode_z(z0[:1], corr_z[:1] if has_corr else None)[resp_mod].shape[1]
        p0_sum = torch.zeros(n_resp, device=device)
        for lo, hi in chunks():
            yb = adapter.decode_z(z0[lo:hi], corr_z[lo:hi] if has_corr else None)
            p0_sum += yb[resp_mod].sum(0)
        p0 = (p0_sum / n).cpu().numpy().astype(np.float32)

    resp_names = [None] * n_resp
    for name, j in resp_index.items():
        resp_names[j] = name

    silenced_features = list(groups.keys())
    D = np.empty((len(silenced_features), n_resp), dtype=np.float32)
    kept = []
    row = 0
    t0 = time.time()
    for ai, silenced in enumerate(silenced_features):
        f = silenced_index[silenced]
        comb = f if silence_mod == 0 else switch + f
        mask_cpu = x_cpu[:, comb] > 0             # cells where this feature is detected
        if int(mask_cpu.sum()) < min_cells:
            continue

        # Refit z to the silenced data. The loss is a sum over cells, so accumulating
        # gradients over all batches before one step gives the full-batch gradient.
        opt = torch.optim.Adam(rep.parameters(), lr=1e-2, weight_decay=1e-4, betas=(0.5, 0.7))
        for _ in range(steps):
            opt.zero_grad()
            for lo, hi in chunks():
                tgt = x_cpu[lo:hi, sil_lo:sil_hi].to(device).clone()  # only this batch and modality
                tgt[:, f] = 0.0                                       # silence the feature
                yb = adapter.decode_z(rep.z[lo:hi], corr_z[lo:hi] if has_corr else None)
                loss = adapter.decoder_loss(yb[silence_mod], tgt,
                                            scale=lib[lo:hi, silence_mod].unsqueeze(1),
                                            mod_id=silence_mod, gene_id=f)
                loss.backward()
                del yb, tgt
            opt.step()

        # delta_j = sum over batches of sum_{i in C_f} [s_j(z_i') - s_j(z_i)], divided by |C_f|.
        with torch.no_grad():
            sum_d = torch.zeros(n_resp, device=device)
            cnt = 0
            for lo, hi in chunks():
                m = mask_cpu[lo:hi]
                if not bool(m.any()):
                    continue
                m_dev = m.to(device)
                y_pert = adapter.decode_z(rep.z[lo:hi], corr_z[lo:hi] if has_corr else None)[resp_mod]
                y_base = adapter.decode_z(z0[lo:hi], corr_z[lo:hi] if has_corr else None)[resp_mod]
                sum_d += (y_pert - y_base)[m_dev].sum(0)
                cnt += int(m.sum())
                del y_pert, y_base, m_dev
            d = (sum_d / cnt).cpu().numpy()

        rep.z.data.copy_(z0)                      # restore the baseline for the next feature
        D[row] = d; kept.append(silenced); row += 1
        if (ai + 1) % 500 == 0:
            log(f"  {ai + 1}/{len(silenced_features)} silenced features ({(time.time() - t0) / 60:.1f} min)")
    return D[:row], kept, p0, resp_names


def compute_cell_deltas(adapter, silenced, silenced_index, resp_cols, direction,
                        steps=1, cell_batch=8192):
    """Per-cell deltas for one silenced feature, for example to draw a cell-by-target
    heatmap.

    Silences f exactly as compute_deltas does, but returns the per-cell terms
    s_j(z_i') - s_j(z_i) for i in C_f instead of their mean, restricted to the requested
    response columns. Averaging the rows of delta_cells therefore reproduces the matching
    entries of compute_deltas' D (tests/test_cell_deltas.py checks this).

    Parameters
    ----------
    adapter : MultiDGDAdapter
        Trained model with per-cell representations already learned.
    silenced : str
        Feature to silence.
    silenced_index : dict
        Maps each feature to silence to its index within its own modality.
    resp_cols : sequence of int
        Response-modality indices to keep, for example the candidate peaks of one gene.
    direction : str
        "gene2peak" or "peak2gene", as in compute_deltas.
    steps : int, optional
        Optimizer steps used to update the cell representations (default 1).
    cell_batch : int, optional
        Number of cells decoded at a time (default 8192).

    Returns
    -------
    delta_cells : numpy.ndarray
        float32, shape (|C_f|, len(resp_cols)); entry (i, j) is s_j(z_i') - s_j(z_i).
    cell_idx : numpy.ndarray
        Row indices of the cells in C_f, in the row order of delta_cells.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    silence_mod = 0 if direction == "gene2peak" else 1
    resp_mod = 1 - silence_mod
    switch = adapter.modality_switch
    resp_cols = np.asarray(list(resp_cols), dtype=np.int64)

    x_cpu = adapter.counts
    n = x_cpu.shape[0]
    sil_lo, sil_hi = (0, switch) if silence_mod == 0 else (switch, x_cpu.shape[1])
    lib = adapter.library.to(device)
    rep = adapter.test_rep
    has_corr = adapter.has_correction
    corr_z = adapter.correction_z
    z0 = rep.z.detach().clone()

    def chunks():
        """Yield (start, stop) row ranges of at most cell_batch cells."""
        for lo in range(0, n, cell_batch):
            yield lo, min(lo + cell_batch, n)

    f = silenced_index[silenced]
    comb = f if silence_mod == 0 else switch + f
    mask_cpu = x_cpu[:, comb] > 0
    cell_idx = np.nonzero(mask_cpu.cpu().numpy() if hasattr(mask_cpu, "cpu") else np.asarray(mask_cpu))[0]

    opt = torch.optim.Adam(rep.parameters(), lr=1e-2, weight_decay=1e-4, betas=(0.5, 0.7))
    for _ in range(steps):
        opt.zero_grad()
        for lo, hi in chunks():
            tgt = x_cpu[lo:hi, sil_lo:sil_hi].to(device).clone()
            tgt[:, f] = 0.0
            yb = adapter.decode_z(rep.z[lo:hi], corr_z[lo:hi] if has_corr else None)
            loss = adapter.decoder_loss(yb[silence_mod], tgt,
                                        scale=lib[lo:hi, silence_mod].unsqueeze(1),
                                        mod_id=silence_mod, gene_id=f)
            loss.backward()
            del yb, tgt
        opt.step()

    cols = torch.as_tensor(resp_cols, device=device)
    rows = []
    with torch.no_grad():
        for lo, hi in chunks():
            m = mask_cpu[lo:hi]
            if not bool(m.any() if hasattr(m, "any") else np.any(m)):
                continue
            m_dev = (m.to(device) if hasattr(m, "to") else torch.as_tensor(np.asarray(m), device=device))
            y_pert = adapter.decode_z(rep.z[lo:hi], corr_z[lo:hi] if has_corr else None)[resp_mod]
            y_base = adapter.decode_z(z0[lo:hi], corr_z[lo:hi] if has_corr else None)[resp_mod]
            diff = (y_pert - y_base)[:, cols][m_dev]
            rows.append(diff.cpu().numpy())
            del y_pert, y_base, m_dev

    rep.z.data.copy_(z0)
    delta_cells = np.concatenate(rows, axis=0).astype(np.float32) if rows \
        else np.empty((0, len(resp_cols)), dtype=np.float32)
    return delta_cells, cell_idx
