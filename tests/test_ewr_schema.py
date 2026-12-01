"""Unit tests for the fixed 6-field EWR Pydantic schema and serialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ewr import (
    EWR,
    FORBIDDEN_OBS_FIELDS,
    ewr_from_json,
    ewr_hash,
    ewr_json_schema,
    ewr_to_json,
)
from sim.templates import build_drawer_ewr, build_pick_place_ewr, build_push_ewr


def test_ewr_has_exact_six_top_level_fields() -> None:
    expected = {"entities", "relations", "dynamics", "task", "observation", "randomization"}
    assert set(EWR.model_fields.keys()) == expected
    schema = ewr_json_schema()
    assert set(schema["properties"].keys()) == expected


def test_ewr_roundtrip_serialization_and_hash_stability() -> None:
    for builder in (build_push_ewr, build_pick_place_ewr, build_drawer_ewr):
        ewr = builder()
        raw = ewr_to_json(ewr)
        restored = ewr_from_json(raw)
        assert restored == ewr
        assert ewr_hash(restored) == ewr_hash(ewr)


def test_ewr_rejects_illegal_physical_parameters() -> None:
    data = build_push_ewr().model_dump()

    # Negative mass
    bad_mass = build_push_ewr().model_dump()
    bad_mass["entities"]["objects"][0]["mass"] = -0.1
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_mass)

    # Zero size
    bad_size = build_push_ewr().model_dump()
    bad_size["entities"]["objects"][0]["size"] = [0.025, 0.0, 0.025]
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_size)

    # Wrong size dimension count for sphere
    bad_shape = build_push_ewr().model_dump()
    bad_shape["entities"]["objects"][0]["shape"] = "sphere"
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_shape)

    # Illegal friction (> 2.0 or <= 0)
    bad_fric = build_push_ewr().model_dump()
    bad_fric["entities"]["objects"][0]["friction"] = [0.0, 0.005, 0.0001]
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_fric)

    # Extra unknown top-level field forbidden
    bad_extra = dict(data)
    bad_extra["unknown_key"] = 123
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_extra)


def test_ewr_rejects_forbidden_observation_leakage_fields() -> None:
    for forbidden in sorted(FORBIDDEN_OBS_FIELDS):
        bad = build_push_ewr().model_dump()
        bad["observation"]["fields"] = ["ee_pos", forbidden]
        with pytest.raises(ValidationError):
            EWR.model_validate(bad)

    bad_img = build_push_ewr().model_dump()
    bad_img["observation"]["include_images"] = True
    with pytest.raises(ValidationError):
        EWR.model_validate(bad_img)
