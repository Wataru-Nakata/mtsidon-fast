"""Fast standalone inference for MT-Sidon."""

from .activity import read_rttm
from .api import MTSidon, Result

__version__ = "0.1.0"
__all__ = ["MTSidon", "Result", "read_rttm"]
