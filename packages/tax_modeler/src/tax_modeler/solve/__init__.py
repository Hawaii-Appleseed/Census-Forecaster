"""Search over policies: find the setting that reaches a revenue goal, and the choices around it.

``scorer``: one reform's revenue on the simulator population, thousands of times (the pipeline's own scoring functions).
``levers``: the parts of a reform a search can move. ``search``: one lever to a goal, menus of two levers, the range of
assumptions under which a plan reaches a goal, and the difference between two drafts. ``analyses/solve_policy.py`` is
the command.
"""
