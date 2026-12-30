"""Leakage / protocol tests for the frozen final evaluation (D-33)."""
import json
import re
from pathlib import Path

import pytest

from ml import config as C
from ml import final_evaluation as FE

ROOT = Path(__file__).resolve().parent.parent


def test_only_final_evaluation_module_reads_test_csv():
    offenders = []
    # lecturer-update modules (docs/DECISIONS.md D-49/D-50) read the Test split on purpose: D-49 for one descriptive evaluation after the freeze,
    # D-50 because the nested cross-validation uses all 5,110 rows. The first-study protocol (D-33) is unchanged for every other module.
    allowed = {"final_evaluation.py", "lecturer_update.py", "nested_cv.py", "model_final.py", "model_final_global.py"}
    for p in list((ROOT / "ml").glob("*.py")):
        if p.name not in allowed and re.search(r"test\.csv|\"test\"|'test'", p.read_text(encoding="utf-8")):
            # experiments.load_splits mentions 'test' only to say it is NOT loaded; make sure it never reads it
            txt = p.read_text(encoding="utf-8")
            if re.search(r"read_csv\([^)]*test", txt):
                offenders.append(p.name)
    assert not offenders


def test_notebooks_before_final_do_not_load_test():
    for nb in ["01_data_analysis", "02_baseline", "03_oversampling", "04_smote", "04b_smotenc_consistency", "05_class_weighting", "06_threshold"]:
        p = ROOT / "notebooks" / f"{nb}.ipynb"
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            assert "test.csv" not in txt and "run_final_test" not in txt, nb


def test_load_splits_returns_train_and_val_only():
    from ml.experiments import load_splits
    out = load_splits()
    assert len(out) == 2 and [len(d) for d in out] == [3066, 1022]


def test_refuses_without_frozen_file(tmp_path, monkeypatch):
    monkeypatch.setattr(FE, "FROZEN", tmp_path / "nope.json")
    monkeypatch.setattr(FE, "TEST_OUT", tmp_path / "out.json")
    with pytest.raises(RuntimeError, match="freeze"):
        FE.run_final_test()
    assert not (tmp_path / "out.json").exists()


def test_detects_changed_model_policy_or_config(tmp_path, monkeypatch):
    monkeypatch.setattr(FE, "FROZEN", tmp_path / "f.json")
    ap = {"baseline": {"model_file": "models/baseline_logreg.joblib", "policy": {"threshold": 0.5}}}
    FE.freeze(ap, "baseline", {})
    assert FE.verify_frozen()["winner"] == "baseline"
    rec = json.loads((tmp_path / "f.json").read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(rec)); bad["approaches"]["baseline"]["policy"] = {"threshold": 0.4}
    (tmp_path / "f.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="policy"):
        FE.verify_frozen()
    bad = json.loads(json.dumps(rec)); bad["approaches"]["baseline"]["model_sha256"] = "0" * 64
    (tmp_path / "f.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="model file"):
        FE.verify_frozen()
    bad = json.loads(json.dumps(rec)); bad["config"]["GATE_MIN_RECALL"] = 0.1
    (tmp_path / "f.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="configuration"):
        FE.verify_frozen()


def test_existing_result_is_returned_without_reevaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(FE, "TEST_OUT", tmp_path / "t.json")
    monkeypatch.setattr(FE, "FROZEN", tmp_path / "missing.json")
    (tmp_path / "t.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    assert FE.run_final_test() == {"x": 1}          # no peeking again, no freeze check needed
