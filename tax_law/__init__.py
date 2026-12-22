"""Hawaiʻi tax law as dated, cited records, and a lookup by tax year. See README.md.

Sits outside every workspace package on purpose, like ``fiscal_notes/``: nothing here is hashed by
``common.fingerprint``. The model reads the values ``export`` writes into it, so an edit moves nothing until then. It imports ``tax_modeler`` only in
``model_check``, and in ``overlay`` for the plan format; nothing in the model imports it.
"""
from tax_law.corpus import LATEST_SESSION, Corpus, Law, LawError, Record, load

__all__ = ["LATEST_SESSION", "Corpus", "Law", "LawError", "Record", "load"]
