"""Check the provenance records that the result functions accept."""

from __future__ import annotations

import numpy as np
import pytest

landfold = pytest.importorskip("landfold")

POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [2.0, 3.0]])
RESULTS = [
    lambda points, metadata: landfold.embed_euclid_result(points, metadata=metadata),
    lambda points, metadata: landfold.project_euclid_result(
        points, points, points, metadata=metadata
    ),
    lambda points, metadata: landfold.fes_xy_result(points, metadata=metadata),
]


def record(**changes: object) -> dict[str, object]:
    fields = {
        "schema": "landfold.provenance.v1",
        "run_id": "run-42",
        "input_digest": "sha256:" + "a" * 64,
        "engine_id": "eon",
        "protocol_family": "eon.objective",
        "protocol_major": 1,
        "protocol_minor": 0,
        "abi_layout_revision": 3,
        "dlpack_major": 1,
        "dlpack_minor": 0,
    }
    return fields | changes


@pytest.mark.parametrize("result", RESULTS)
def test_results_keep_the_record_of_a_supported_producer(result) -> None:
    metadata = {"provenance": record(protocol_minor=np.int64(4)), "note": "kept"}
    assert result(POINTS, metadata)["metadata"] == metadata


@pytest.mark.parametrize("result", RESULTS)
@pytest.mark.parametrize(
    "changes, message",
    [
        ({"protocol_major": 2}, "eon.objective artifact: protocol 2"),
        (
            {"protocol_family": "eindir.objective", "abi_layout_revision": 1},
            "eindir.objective artifact: eindir objective layout 1",
        ),
        ({"schema": "landfold.provenance.v2"}, "landfold.provenance.v2"),
        ({"schema": ""}, "expected provenance schema"),
        ({"input_digest": "sha256:abc"}, "64 hexadecimal"),
        ({"protocol_minor": 1.5}, "provenance.protocol_minor"),
        ({"run_id": b"run-42"}, "provenance"),
    ],
)
def test_results_refuse_a_record_before_they_read_the_points(
    result, changes: dict[str, object], message: str
) -> None:
    points = np.full((5, 2), np.nan)
    with pytest.raises(ValueError, match=message):
        result(points, {"provenance": record(**changes)})


@pytest.mark.parametrize("metadata", [None, {}, {"provenance": "run-42"}])
def test_results_need_a_record(metadata: dict[str, object] | None) -> None:
    for result in RESULTS:
        with pytest.raises(ValueError, match="provenance"):
            result(POINTS, metadata)
