import json
from dataclasses import replace
from importlib import resources
from typing import Any

import pytest
from factories import report
from jsonschema import Draft202012Validator
from tame_mt.report import SCHEMA_VERSION, render, to_dict, to_json
from tame_mt.types import Estimate, Summary


def schema() -> dict[str, Any]:
    path = resources.files("tame_mt") / "schemas" / "report.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def objects(node: Any) -> list[dict[str, Any]]:
    found = [node] if isinstance(node, dict) and "properties" in node else []
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
    return found + [item for child in children for item in objects(child)]


@pytest.mark.parametrize("minimal", [False, True])
def test_json_matches_the_schema_and_is_deterministic(minimal: bool) -> None:
    Draft202012Validator.check_schema(schema())
    text = to_json(report(minimal=minimal))
    assert text == to_json(report(minimal=minimal))
    assert text.endswith("}\n")
    payload = json.loads(text)
    assert payload == json.loads(json.dumps(to_dict(report(minimal=minimal))))
    Draft202012Validator(schema()).validate(payload)
    assert payload["schema_version"] == SCHEMA_VERSION == 2


def test_json_has_the_agreed_shape() -> None:
    payload = json.loads(to_json(report()))
    assert list(payload) == [
        "schema_version", "tame_version", "signature", "unicode_version", "config",
        "metric_signatures", "data", "exposure", "tm", "systems", "comparisons", "warnings",
    ]  # fmt: skip
    assert list(payload["exposure"]) == ["source", "target", "pair"]
    assert payload["exposure"]["pair"]["at_least"]["0.85"] == 0.1234
    assert payload["config"]["ngram_orders"] == [3, 4, 5]
    system = payload["systems"][1]
    assert system["name"] == "modèle 測試"
    assert system["bins"][0] == {
        "name": "exact", "count": 0, "mean_source": None, "scores": {}, "tm_gain": {},
    }  # fmt: skip
    assert system["corpus"]["scores"]["chrf++"] == {"value": 50.0, "low": None, "high": None}
    assert "測試" in to_json(report())


def test_schema_is_strict() -> None:
    nested = objects(schema())
    assert len(nested) >= 9
    for item in nested:
        assert item.get("additionalProperties") is False
        assert set(item.get("required", [])) == set(item["properties"])
    validator = Draft202012Validator(schema())
    good = json.loads(to_json(report()))
    edits: list[tuple[list[Any], Any]] = [
        (["schema_version"], 1),
        (["exposure", "pair", "mean"], 1.5),
        (["exposure", "source", "defined"], -1),
        (["data", "train_source_hash"], "xyz"),
        (["systems", 0, "bins", 0, "name"], "topk"),
        (["comparisons", 0, "p_value"], 0),
        (["config", "ngram_orders"], [7]),
    ]
    for path, value in edits:
        bad = json.loads(json.dumps(good))
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        assert not validator.is_valid(bad), path


def test_json_rejects_non_finite_values() -> None:
    for bad in (float("nan"), float("inf")):
        broken = replace(report(), source=Summary(1, 0, bad, 0.0, 0.0, 0.0, {}))
        with pytest.raises(ValueError, match=r"."):
            to_json(broken)


def test_text_shows_every_result_with_correct_names() -> None:
    text = render(report())
    for expected in (
        "BLEU", "chrF2", "chrF2++", "comet", "baseline", "modèle 測試", "TM",
        "31.25", "29.50", "33.00", "0.8125", "PairLeak@0.85", "12.34%", "ExposureGap", "20.75",
        "exact", "near", "medium", "far", "clean", "p=0.0312", "-1.50", "n=12",
        "Only 12 segments are in the near bin.", "tame-mt|test-signature", "n/a",
    ):  # fmt: skip
        assert expected in text, expected
    for old in ("TopK", "GenGap", "memoriz", "None", "nan"):
        assert old not in text, old
    assert all(line == line.rstrip() for line in text.splitlines())


def test_text_marks_small_groups_and_handles_missing_parts() -> None:
    lines = render(report()).splitlines()
    near = [line for line in lines if "n=12" in line]
    assert near
    assert all("*" in line for line in near)
    assert not any("*" in line for line in lines if "n=45" in line)
    assert any("*" in line and "30" in line and "n=" not in line for line in lines)
    minimal = render(report(minimal=True))
    assert "PairLeak" not in minimal
    assert "None" not in minimal


def test_text_shows_negative_and_unbounded_estimates() -> None:
    base = report()
    corpus = replace(base.systems[0].corpus, scores={"bleu": Estimate(12.0)})
    text = render(replace(base, systems=(replace(base.systems[0], corpus=corpus),)))
    assert "12.00" in text
    assert "None" not in text
