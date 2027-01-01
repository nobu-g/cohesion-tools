import io
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from rhoknp import Document

from cohesion_tools.evaluators.cohesion import CohesionEvaluator
from cohesion_tools.evaluators.pas import PASAnalysisEvaluator
from cohesion_tools.task import Task

if TYPE_CHECKING:
    from cohesion_tools.evaluators.utils import F1Metric


def test_to_dict(
    data_dir: Path, predicted_documents: list[Document], gold_documents: list[Document], scorer: CohesionEvaluator
) -> None:
    expected_scores = json.loads(data_dir.joinpath("expected/score/0.json").read_text(encoding="utf-8"))
    score = scorer.run(predicted_documents, gold_documents).to_dict()
    for task in [*[f"pas_{c}" for c in scorer.pas_cases], "bridging", "coreference"]:
        task_result = score[task]
        for anal, actual in task_result.items():
            expected: dict = expected_scores[task][anal]
            assert expected["denom_precision"] == actual.tp_fp
            assert expected["denom_recall"] == actual.tp_fn
            assert expected["tp"] == actual.tp


def test_pas_only(
    data_dir: Path, predicted_documents: list[Document], gold_documents: list[Document], scorer: CohesionEvaluator
) -> None:
    expected_scores = json.loads(data_dir.joinpath("expected/score/0.json").read_text(encoding="utf-8"))
    scorer.tasks = [Task.PAS_ANALYSIS]
    score = scorer.run(predicted_documents, gold_documents).to_dict()
    for task in [f"pas_{c}" for c in scorer.pas_cases]:
        task_result = score[task]
        for anal, actual in task_result.items():
            expected: dict = expected_scores[task][anal]
            assert expected["denom_precision"] == actual.tp_fp
            assert expected["denom_recall"] == actual.tp_fn
            assert expected["tp"] == actual.tp


def test_bridging_only(
    data_dir: Path, predicted_documents: list[Document], gold_documents: list[Document], scorer: CohesionEvaluator
) -> None:
    expected_scores = json.loads(data_dir.joinpath("expected/score/0.json").read_text(encoding="utf-8"))
    scorer.tasks = [Task.BRIDGING_REFERENCE_RESOLUTION]
    score = scorer.run(predicted_documents, gold_documents).to_dict()
    task = "bridging"
    task_result = score[task]
    for anal, actual in task_result.items():
        expected: dict = expected_scores[task][anal]
        assert expected["denom_precision"] == actual.tp_fp
        assert expected["denom_recall"] == actual.tp_fn
        assert expected["tp"] == actual.tp


def test_coreference_only(
    data_dir: Path, predicted_documents: list[Document], gold_documents: list[Document], scorer: CohesionEvaluator
) -> None:
    expected_scores = json.loads(data_dir.joinpath("expected/score/0.json").read_text(encoding="utf-8"))
    scorer.tasks = [Task.COREFERENCE_RESOLUTION]
    score = scorer.run(predicted_documents, gold_documents).to_dict()
    task = "coreference"
    task_result = score[task]
    for anal, actual in task_result.items():
        expected: dict = expected_scores[task][anal]
        assert expected["denom_precision"] == actual.tp_fp
        assert expected["denom_recall"] == actual.tp_fn
        assert expected["tp"] == actual.tp


def test_score_addition(
    data_dir: Path, predicted_documents: list[Document], gold_documents: list[Document], scorer: CohesionEvaluator
) -> None:
    expected_scores = json.loads(data_dir.joinpath("expected/score/0.json").read_text(encoding="utf-8"))
    score1 = scorer.run(predicted_documents, gold_documents)
    score2 = scorer.run(predicted_documents, gold_documents)
    score = score1 + score2
    score_dict = score.to_dict()
    for case in [f"pas_{c}" for c in scorer.pas_cases]:
        case_result = score_dict[case]
        for analysis in PASAnalysisEvaluator.ARGUMENT_TYPE_TO_ANALYSIS_TYPE.values():
            expected: dict = expected_scores[case][analysis]
            actual: F1Metric = case_result[analysis]
            assert actual.tp_fp == expected["denom_precision"] * 2
            assert actual.tp_fn == expected["denom_recall"] * 2
            assert actual.tp == expected["tp"] * 2


def test_identical_document(gold_documents: list[Document], scorer: CohesionEvaluator) -> None:
    score = scorer.run(gold_documents, gold_documents)
    score_dict = score.to_dict()
    for value1 in score_dict.values():
        for value2 in value1.values():
            assert value2.tp_fp == value2.tp_fn == value2.tp


def test_export_txt(
    data_dir: Path,
    tmp_path: Path,
    predicted_documents: list[Document],
    gold_documents: list[Document],
    scorer: CohesionEvaluator,
) -> None:
    score = scorer.run(predicted_documents, gold_documents)
    with io.StringIO() as string:
        score.export_txt(string)
        string_actual = string.getvalue()
    string_expected = data_dir.joinpath("expected/score/0.txt").read_text(encoding="utf-8")
    assert string_actual == string_expected
    output_path = tmp_path / "score.txt"
    score.export_txt(output_path)
    assert output_path.read_text(encoding="utf-8") == string_expected


@pytest.mark.parametrize(
    ("tasks", "expected"),
    [
        ([Task.COREFERENCE_RESOLUTION], "task,endophora,exophora,all\ncoreference,0.0,0.0,0.0\n"),
        (
            [Task.BRIDGING_REFERENCE_RESOLUTION],
            (
                "task,dep,zero_endophora,exophora,endophora,zero,dep_zero,all\n"
                "bridging_ノ,1.0,0.0,0.0,1.0,0.0,1.0,1.0\n"
                "bridging,1.0,0.0,0.0,1.0,0.0,1.0,1.0\n"
            ),
        ),
        (
            [Task.BRIDGING_REFERENCE_RESOLUTION, Task.COREFERENCE_RESOLUTION],
            (
                "task,dep,zero_endophora,exophora,endophora,zero,dep_zero,all\n"
                "bridging_ノ,1.0,0.0,0.0,1.0,0.0,1.0,1.0\n"
                "bridging,1.0,0.0,0.0,1.0,0.0,1.0,1.0\n"
                "coreference,,,0.0,0.0,,,0.0\n"
            ),
        ),
    ],
)
def test_export_csv_without_pas(
    tasks: list[Task],
    expected: str,
    predicted_documents: list[Document],
    gold_documents: list[Document],
    scorer: CohesionEvaluator,
) -> None:
    scorer.tasks = tasks
    score = scorer.run(predicted_documents, gold_documents)
    output = io.StringIO()
    score.export_csv(output)
    assert output.getvalue() == expected


def test_export_csv(
    data_dir: Path,
    tmp_path: Path,
    predicted_documents: list[Document],
    gold_documents: list[Document],
    scorer: CohesionEvaluator,
) -> None:
    score = scorer.run(predicted_documents, gold_documents)
    with io.StringIO() as string:
        score.export_csv(string)
        string_actual = string.getvalue()
    string_expected = data_dir.joinpath("expected/score/0.csv").read_text(encoding="utf-8")
    assert string_actual == string_expected
    output_path = tmp_path / "score.csv"
    score.export_csv(output_path)
    assert output_path.read_text(encoding="utf-8") == string_expected
