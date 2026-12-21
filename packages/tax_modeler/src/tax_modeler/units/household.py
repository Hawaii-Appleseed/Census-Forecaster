"""Plain-Python household and person records for tax-unit construction.

The constructor and the rules (dependents, claimants, filing status) read a handful of values from each person, a few
times each. On pandas frames of two or three rows that costs far more than the rules: boolean-mask indexing, ``.copy``,
``iterrows`` and ``.loc`` scalar gets dominated a build. A household is converted once, here, into a :class:`Household`
of :class:`Person` dicts, and the rules read those.

A :class:`Person` answers what the rules ask of a ``pd.Series`` row: ``person[col]``, ``person.get(col, default)``,
``col in person``, ``person.name`` (the person's id), ``person.index`` (the columns) and ``person.to_dict()``. Its
values are what ``frame.loc[id]`` would hold: numpy scalars for numeric columns, ``str`` for string ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


class Person(dict):
    """One person's values by column; ``name`` is the person id (the index label), ``pos`` the row in the source frame."""

    __slots__ = ("name", "pos")

    def __init__(self, values=(), name=None, pos=None):
        super().__init__(values)
        self.name = name
        self.pos = pos

    @property
    def index(self):
        return self.keys()

    def to_dict(self) -> dict:
        return dict(self)


class Household:
    """The members of one household, in frame order, with lookup by person id."""

    __slots__ = ("persons", "ids", "columns", "_by_id")

    def __init__(self, persons: Sequence[Person], columns: Iterable[str] = ()):
        self.persons = list(persons)
        self.ids = [p.name for p in self.persons]
        self.columns = columns if isinstance(columns, (set, frozenset)) else frozenset(columns)
        self._by_id = {p.name: p for p in self.persons}

    @property
    def empty(self) -> bool:
        return not self.persons

    @property
    def index(self) -> list:
        return self.ids

    def __len__(self) -> int:
        return len(self.persons)

    def __iter__(self):
        return iter(self.persons)

    def __contains__(self, person_id) -> bool:
        return person_id in self._by_id

    def get(self, person_id, default=None):
        return self._by_id.get(person_id, default)

    def __getitem__(self, person_id) -> Person:
        return self._by_id[person_id]

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> Household:
        """A household from a frame of its members (any index)."""
        cols = list(frame.columns)
        arrays = [list(frame[c].to_numpy()) for c in cols]
        rows = zip(*arrays, strict=True) if cols else [()] * len(frame)
        persons = [Person(zip(cols, row, strict=True), name=pid, pos=None)
                   for pid, row in zip(frame.index, rows, strict=True)]
        return cls(persons, cols)


def as_household(household) -> Household:
    """``household`` as a :class:`Household`: a frame is converted, a Household is returned as it is."""
    return household if isinstance(household, Household) else Household.from_frame(household)


def as_person(person) -> Person:
    """``person`` as a :class:`Person`: a Series is converted, a Person is returned as it is."""
    if isinstance(person, Person):
        return person
    return Person(zip(person.index, list(person.to_numpy()), strict=True), name=person.name)


def as_record(record) -> Person:
    """A household-level record (``hh_data``): a Series becomes a Person; a Person or dict is returned as it is."""
    if isinstance(record, pd.Series):
        return as_person(record)
    return record


def column_values(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, np.ndarray]:
    return {c: frame[c].to_numpy() for c in columns}
