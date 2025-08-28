"""
The package of the partially-observed time-series classification model ALNN-GRU.

ALNN-GRU is a model for handling irregular time series by using an attention-like mechanism
combined with GRU for sequential modeling.
"""


from .model import ALNN_GRU

__all__ = [
    "ALNN_GRU",
] 