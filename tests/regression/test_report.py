"""Regression tests for report subsets, names, and warnings."""

from __future__ import annotations

import pytest
from tame_mt import Index, audit, score
from tame_mt.errors import InputError
from tame_mt.types import Config


def test_clean_subset_appears_when_every_pair_value_is_undefined() -> None:
    config = Config(samples=0)
    index = Index.build(["alpha beta gamma"], ["uno dos tres"], config)
    # Training targets and a reference exist, so pair exposure is available, but
    # this reference is blank, so every pair value is undefined.
    references = [[""]]
    found = audit(index, ["alpha beta gamma"], references, config)
    report = score(found, references, {"system": ["uno dos tres"]}, config=config)
    assert report.target is not None
    assert (report.target.defined, report.target.undefined) == (0, 1)
    assert report.pair is not None
    assert (report.pair.defined, report.pair.undefined) == (0, 1)
    clean = report.systems[0].clean
    assert clean is not None
    assert clean.count == 1


@pytest.mark.parametrize("name", ["TM ", " TM", "\tTM\n"])
def test_reserved_tm_names_are_checked_after_stripping(name: str) -> None:
    config = Config(samples=0)
    index = Index.build(["alpha beta gamma"], ["uno dos tres"], config)
    references = [["uno dos tres"]]
    found = audit(index, ["alpha beta gamma"], references, config)
    with pytest.raises(InputError, match="reserved"):
        score(found, references, {name: ["uno dos tres"]}, config=config)


def test_blank_source_warning_describes_its_missing_exposure() -> None:
    config = Config(samples=0)
    index = Index.build(["alpha beta gamma"], ["uno dos tres"], config)
    references = [["uno dos tres", "uno dos tres"]]
    found = audit(index, ["", "alpha beta gamma"], references, config)
    report = score(found, references, {"system": ["uno dos tres", ""]}, config=config)
    # The blank source has no source exposure, but it still has target exposure.
    assert report.target is not None
    assert report.target.defined == 2
    warning = next(message for message in report.warnings if "blank" in message)
    assert "no source or pair exposure" in warning
    assert "in no bin" in warning
