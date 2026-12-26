"""Dataset adapters: add a RadarSequence subclass to DATASETS to support a new dataset."""
from .base import RadarScan, RadarSequence
from .boreas import BoreasSequence
from .canoe import CanoeSequence
from .mulran import MulranSequence

DATASETS = [BoreasSequence, CanoeSequence, MulranSequence]


def open_sequence(path, dataset=None):
    """Sequence at `path`, with the named dataset adapter or the first one that matches."""
    if dataset is not None:
        for cls in DATASETS:
            if cls.name == dataset:
                return cls(path)
        raise ValueError(f"Unknown dataset '{dataset}', known: {[c.name for c in DATASETS]}")
    for cls in DATASETS:
        if cls.matches(path):
            return cls(path)
    raise ValueError(f"No dataset adapter recognises {path}")
