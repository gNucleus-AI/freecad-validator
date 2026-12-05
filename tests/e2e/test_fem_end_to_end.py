"""Opt-in end-to-end FEM replay using a generated, non-sensitive fixture."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from freecad_validator._freecad_loader import resolve_freecad_command
from freecad_validator.fem import FEMValidator
from freecad_validator.fem.step_interface import FCSTD_ADAPTER


@pytest.mark.needs_freecad
def test_material_counts_from_real_freecad_solids(tmp_path):
    output = tmp_path / "materials.json"
    checker = Path(__file__).with_name("check_fem_material_counts.py")
    subprocess.run(
        [resolve_freecad_command(), str(checker), FCSTD_ADAPTER, str(output)],
        check=True,
        timeout=60,
    )
    assert json.loads(output.read_text())["passed"]


@pytest.mark.needs_freecad
@pytest.mark.needs_calculix
@pytest.mark.parametrize("preprocessing", [False, True])
def test_generated_cantilever_replays_with_calculix(tmp_path, preprocessing):
    freecad_cmd = resolve_freecad_command()
    step_path = tmp_path / "cantilever.step"
    reference_path = tmp_path / "reference.FCStd"
    candidate_path = tmp_path / "candidate.FCStd"
    generator = Path(__file__).with_name("generate_fem_fixture.py")

    command = [freecad_cmd, str(generator), str(step_path), str(reference_path)]
    if preprocessing:
        command.append("raw-hole")
    subprocess.run(
        command,
        check=True,
        timeout=180,
    )
    shutil.copy2(reference_path, candidate_path)

    report = FEMValidator(
        freecad_cmd=freecad_cmd,
        timeout_seconds=180,
        require_preprocessing=preprocessing,
    ).validate(
        step_path=str(step_path),
        reference_fcstd=str(reference_path),
        candidate_fcstd=str(candidate_path),
    )

    assert report.overall_score >= 85.0
    assert report.gates_triggered == []
    assert report.runtime_provenance["freecad"].startswith("1.1")
    assert report.runtime_provenance["calculix"]
    if preprocessing:
        assert report.subscores_details["preprocessing"]["multiplier"] == 1.0
        assert report.pass_fail_flags["preprocessing_correct"]


@pytest.mark.needs_freecad
@pytest.mark.needs_calculix
@pytest.mark.parametrize(
    "shear_edit, expected_error",
    [
        ("[]", "missing required fields: MaxShear"),
        ("list(result.MaxShear)[:-1]", "finite and aligned with result nodes"),
        ("[value * 2 for value in result.MaxShear]", "MaxShear"),
    ],
)
def test_generated_cantilever_with_invalid_shear_scores_zero(tmp_path, shear_edit, expected_error):
    freecad_cmd = resolve_freecad_command()
    step_path = tmp_path / "cantilever.step"
    reference_path = tmp_path / "reference.FCStd"
    candidate_path = tmp_path / "candidate.FCStd"
    generator = Path(__file__).with_name("generate_fem_fixture.py")
    subprocess.run(
        [freecad_cmd, str(generator), str(step_path), str(reference_path)],
        check=True,
        timeout=180,
    )
    # Construct an incomplete submission outside the read-only grading path.
    mutation = tmp_path / "remove_shear.py"
    mutation.write_text(
        "import FreeCAD\n"
        f"doc = FreeCAD.openDocument({str(reference_path)!r})\n"
        "result = next(obj for obj in doc.Objects if hasattr(obj, 'MaxShear'))\n"
        "assert len(result.MaxShear) > 0\n"
        f"result.MaxShear = {shear_edit}\n"
        f"doc.saveAs({str(candidate_path)!r})\n"
        "FreeCAD.closeDocument(doc.Name)\n"
    )
    subprocess.run([freecad_cmd, str(mutation)], check=True, timeout=60)
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (reference_path, candidate_path)
    }
    report = FEMValidator(freecad_cmd=freecad_cmd, timeout_seconds=180).validate(
        step_path=str(step_path),
        reference_fcstd=str(reference_path),
        candidate_fcstd=str(candidate_path),
    )
    assert report.overall_score == 0
    assert report.gates_triggered
    assert expected_error in json.dumps(report.to_dict())
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}
