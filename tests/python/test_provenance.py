"""Check the provenance records that the result functions accept."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

landfold = pytest.importorskip("landfold")

POINTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [2.0, 3.0]])
EON_BAND = Path(__file__).parents[1] / "goldens" / "eon_neb"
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
            {"protocol_family": "eindir.objective", "abi_layout_revision": 99},
            "eindir.objective artifact: eindir objective layout 99",
        ),
        ({"schema": "landfold.provenance.v2"}, "landfold.provenance.v2"),
        ({"schema": ""}, "expected provenance schema"),
        ({"input_digest": "sha256:abc"}, "64 hexadecimal"),
        ({"protocol_minor": 1.5}, "provenance.protocol_minor"),
        ({"run_id": b"run-42"}, "not a JSON record"),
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


def test_the_result_of_an_eon_run_returns_to_its_job_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = pytest.importorskip("eon_schema.jobs")
    # The packed form of eOn drops the versions in the engine stamp. Without
    # pycapnp eOn writes JSON, which keeps the whole stamp.
    monkeypatch.setitem(sys.modules, "capnp", None)
    run = jobs.job_result_scalars_from_results_dat(
        (EON_BAND / "results.dat").read_text()
    )
    source = {
        "schema": "landfold.embedding.v1",
        "sourceRunId": "pt-band",
        "inputDigest": "sha256:"
        + hashlib.sha256((EON_BAND / "neb.con").read_bytes()).hexdigest(),
        "engineCompatibility": run["compatibility"]["engine_compatibility"],
    }

    schema, record = landfold.from_eon_artifact(source)
    result = landfold.embed_euclid_result(POINTS, metadata={"provenance": record})
    assert result["schema"] == schema
    entry = landfold.to_eon_artifact(schema, result["metadata"]["provenance"])
    assert entry == source

    wire = jobs.job_result_to_wire(run) | {"landfoldArtifacts": [entry]}
    sent = jobs.job_result_dumps(jobs.job_result_from_wire(wire))
    received = jobs.job_result_to_wire(jobs.job_result_loads(sent))
    assert landfold.from_eon_artifact(received["landfoldArtifacts"][0]) == (
        schema,
        record,
    )


def test_eon_artifacts_need_a_known_schema_and_an_engine_stamp() -> None:
    with pytest.raises(ValueError, match="landfold.analysis.v1"):
        landfold.from_eon_artifact({"schema": "landfold.analysis.v1"})
    with pytest.raises(ValueError, match="stamp of an eOn engine"):
        landfold.to_eon_artifact("landfold.fes.v1", record())
