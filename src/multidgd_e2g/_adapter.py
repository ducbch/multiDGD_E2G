"""All direct calls into multiDGD live in this module.

multiDGD_E2G uses a trained multiDGD model and needs a few of its internals: the decoder,
the learned cell representations, and the stored count data. Keeping every one of those
calls here means a change in multiDGD's code only needs fixing in this file.

The model itself (decoder, mixture prior, representations and training) is entirely
multiDGD's. This module only connects it to the perturbation code.
"""
from __future__ import annotations

import torch


class MultiDGDAdapter:
    """Thin wrapper around a trained multiDGD.DGD model."""

    def __init__(self, model):
        """Wrap an existing multiDGD.DGD model.

        Parameters
        ----------
        model : multiDGD.DGD
            A trained (or newly built) multiDGD model.
        """
        self.model = model

    # Loading and training use multiDGD's own code.
    @classmethod
    def load(cls, adata, save_dir, model_name):
        """Load a saved multiDGD model and wrap it.

        Parameters
        ----------
        adata : anndata.AnnData
            The data the model was trained on, in the same layout.
        save_dir : str
            Folder holding <model_name>.pt and <model_name>_hyperparameters.json.
        model_name : str
            Name the model was saved under.

        Returns
        -------
        MultiDGDAdapter
            The loaded model, wrapped.
        """
        import multiDGD
        return cls(multiDGD.DGD.load(data=adata, save_dir=save_dir, model_name=model_name))

    @classmethod
    def train(cls, adata, save_dir, model_name, latent_dim=20, n_components=None,
              n_epochs=500, random_seed=0):
        """Train a new multiDGD model, save it, and wrap it.

        Parameters
        ----------
        adata : anndata.AnnData
            Combined RNA and ATAC data (see io.build_anndata).
        save_dir : str
            Folder to save the model in.
        model_name : str
            Name to save the model under.
        latent_dim : int, optional
            Size of the latent space (default 20).
        n_components : int or None, optional
            Number of mixture components, usually the number of cell types. None lets
            multiDGD decide.
        n_epochs : int, optional
            Maximum training epochs; early stopping may end sooner (default 500).
        random_seed : int, optional
            Random seed (default 0).

        Returns
        -------
        MultiDGDAdapter
            The trained and saved model, wrapped.
        """
        import multiDGD
        params = {"latent_dimension": int(latent_dim)}
        if n_components is not None:
            params["n_components"] = int(n_components)
        model = multiDGD.DGD(data=adata, parameter_dictionary=params,
                             save_dir=save_dir, model_name=model_name, random_seed=random_seed)
        model.train(n_epochs=n_epochs)
        model.save()
        return cls(model)

    def learn_test_representations(self, adata, n_epochs=20):
        """Learn a latent representation for each cell in adata (multiDGD's predict step)."""
        self.model.predict(testdata=adata, n_epochs=n_epochs)

    # Accessors used by the perturbation code.
    @property
    def counts(self):
        """Dense cells x features count matrix, kept on the CPU."""
        return self.model.test_set.data

    @property
    def library(self):
        """Per-cell library size for each modality, used to scale the decoder output."""
        return self.model.test_set.library

    @property
    def modality_switch(self) -> int:
        """Column where the RNA features end and the ATAC features begin."""
        return int(self.model.test_set.modality_switch)

    @property
    def test_rep(self):
        """The learned per-cell latent representation."""
        return self.model.test_rep

    @property
    def has_correction(self) -> bool:
        """Whether the model includes a batch-correction component."""
        return (getattr(self.model, "correction_gmm", None) is not None) and \
               (getattr(self.model, "correction_test_rep", None) is not None)

    @property
    def correction_z(self):
        """Batch-correction latent for each cell (not trained further), or None."""
        return self.model.correction_test_rep.z.detach() if self.has_correction else None

    def decode_z(self, z_rows, corr_rows):
        """Decode a subset of cells from their latent rows.

        Does the same as multiDGD's predict_from_representation, for a slice of cells. The
        batch-correction rows, if given, are concatenated to z. Returns [rna, atac], each a
        per-cell softmax over that modality's features (every row sums to 1).
        """
        z = z_rows if corr_rows is None else torch.cat((z_rows, corr_rows), dim=1)
        return self.model.decoder(z)

    def decoder_loss(self, y_mod, target, scale, mod_id, gene_id):
        """multiDGD's reconstruction loss for a single feature, used when updating the
        representations."""
        return self.model.decoder.loss(y_mod, target, scale=scale, mod_id=mod_id, gene_id=gene_id)
