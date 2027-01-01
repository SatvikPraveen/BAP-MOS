"""scripts/make_tables.py: which export folder ends up under which method and run name."""

import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_tables.py"


@pytest.fixture
def tables(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    added = []
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "ingest_inference_run", lambda folder, **k: added.append((k["method"], k["run_name"], str(folder))))
    monkeypatch.setattr(module, "ingest_summary", lambda path, **k: added.append((k["method"], k["run_name"], str(path))))
    return module, added


def test_prostate_main(tables, tmp_path):
    module, added = tables
    exports = tmp_path / "inference_output/prostate/pooled"
    for folder in ["bapmos/pooled_seed43_rep2", "bapmos/old_pooled_seed42", "unet/case1", "unet/metrics", "unet/unet_pooled_seed42", "nnunet/pooled_seed44_rep3"]:
        (exports / folder).mkdir(parents=True)
    module.add_prostate_main()
    # the unet seed-42 subfolder comes after the method folder, so it is the one that is kept
    assert [(m, n, f.removeprefix("inference_output/prostate/pooled/")) for m, n, f in added] == [
        ("unet", "pooled_seed42", "unet"),
        ("bapmos", "pooled_seed43_rep2", "bapmos/pooled_seed43_rep2"),
        ("unet", "pooled_seed42", "unet/unet_pooled_seed42"),
        ("nnunet", "pooled_seed44_rep3", "nnunet/pooled_seed44_rep3"),
    ]


def test_prostate_schedules(tables, tmp_path, capsys):
    module, added = tables
    exports = tmp_path / "inference_output/prostate/pooled"
    for folder in ["box/box_pooled_seed42", "box_point/box50_point50_seed43_rep2", "ucb1_global/ucb1_global_seed42", "box_point/.cache"]:
        (exports / folder).mkdir(parents=True)
    module.add_prostate_schedules()
    assert [a[:2] for a in added] == [
        ("box", "pooled_seed42"),
        ("box_point", "box50_point50_seed43_rep2"),
        ("ucb1_global", "ucb1_global_seed42"),
    ]
    assert "point_pooled_seed42: no export" in capsys.readouterr().out


def test_bladder(tables, tmp_path, capsys):
    module, added = tables
    exports = tmp_path / "inference_output/bladder/pfus1"
    for folder in ["unet/unet_pfus1_seed42", "unet/notes"]:
        (exports / folder / "metrics").mkdir(parents=True)
        (exports / folder / "metrics/summary_metrics.csv").touch()
    (exports / "unet/unet_pfus1_seed43_rep2").mkdir()
    module.add_bladder()
    assert [a[:2] for a in added] == [("unet", "pfus1_seed42")]
    assert "unet_pfus1_seed43_rep2: no metrics" in capsys.readouterr().out


def test_tables_are_written(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    real = module.ingest_summary
    monkeypatch.setattr(module, "ingest_summary", lambda path, **k: real(tmp_path / path, **k))
    for seed, dice in [("seed42", 0.8), ("seed43_rep2", 0.9)]:
        metrics = tmp_path / f"inference_output/bladder/pfus1/unet/unet_pfus1_{seed}/metrics"
        metrics.mkdir(parents=True)
        (metrics / "summary_metrics.csv").write_text(f"organ,n_slices,dice_mean,msd_mm_mean,hd95_mm_mean\nBladder,5,{dice},2,4\n")
    module.add_bladder()
    module.build_corpus("bladder", repo=tmp_path)
    with open(tmp_path / "results/bladder/pfus1/combined/bladder_pfus1_bladder_mean_std.csv", newline="") as f:
        (row,) = csv.DictReader(f)
    assert (row["method"], row["n_seeds"], float(row["dice_mean"])) == ("unet", "2", 0.85)
