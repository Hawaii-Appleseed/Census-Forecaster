"""The state's general fund plan, line by line: a backtest of the lines it holds flat. See README.md.

Sits outside every workspace package on purpose, like ``tax_law/`` and ``fiscal_notes/``: nothing here is hashed by
``common.fingerprint`` and nothing in the model imports it, so it cannot move a published number.
"""
