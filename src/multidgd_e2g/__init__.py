"""multiDGD_E2G: genome-wide enhancer-gene linking by in-silico perturbation with multiDGD.

multiDGD (Schuster et al., Nat Commun 2024) showed that silencing a feature in a trained
model and watching the other modality respond can point to regulatory links. multiDGD_E2G
turns that idea into a genome-wide tool. It silences each gene (or peak) in turn, measures
the predicted change in the other modality while processing cells in batches to keep GPU
memory in check, and scores each change into a p-value.

Main functions:
    from multidgd_e2g import MultiDGDAdapter, compute_deltas, score_from_deltas, records_to_p2g
    from multidgd_e2g import io
"""
from .scoring import score_from_deltas, records_to_p2g, bh_fdr
from . import io

# The torch-based functions are imported only when first used, so the I/O helpers and the
# prep command work without torch installed.
_LAZY = {"MultiDGDAdapter": "._adapter",
         "compute_deltas": ".perturbation", "compute_cell_deltas": ".perturbation"}


def __getattr__(name):
    """Import the torch-based functions the first time they are accessed.

    This keeps the package import and the I/O helpers usable on a machine without torch or
    multiDGD.

    Parameters
    ----------
    name : str
        Name of the attribute being accessed.

    Returns
    -------
    Any
        The requested function or class.

    Raises
    ------
    AttributeError
        If name is not one of the lazily imported names.
    """
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(_LAZY[name], __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MultiDGDAdapter", "compute_deltas", "compute_cell_deltas",
    "score_from_deltas", "records_to_p2g", "bh_fdr", "io",
]
__version__ = "0.1.0"
