import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from baseline_data import ASPECTS
from TCVA_losses import loss_policy, sentiment_loss
from run_vnscl_c0_c4 import BASE, Experiment, SEEDS, check_pair, fixed_configs
from run_vnscl_study import aggregate, paired, screen
from vnscl_audit import diagnostics, matrix
from vnscl_metrics import read, save, score_suite


def test_loss_weights():
    torch = pytest.importorskip("torch")
    counts = [900, 90, 10, 0]
    train = dict(class_counts={a: dict(enumerate(counts)) for a in ASPECTS})
    for kind in ("weighted_ce", "sqrt_ce", "capped_ce"):
        policy = loss_policy(train, kind)
        w = policy["class_weights"][0]
        assert w[3] == 0 and np.dot(w, counts) == pytest.approx(1000)
        if kind == "sqrt_ce":
            assert w[2] / w[0] == pytest.approx(90**0.5)
        if kind == "capped_ce":
            assert w[2] / w[0] == pytest.approx(5 * 2.7)
        x = torch.zeros((1, 4), requires_grad=True)
        loss = sentiment_loss(x, torch.tensor([2]), 0, policy)
        assert loss.item() == pytest.approx(w[2] * np.log(4))
        loss.backward()
        assert torch.isfinite(x.grad).all()
    for gamma in (1.0, 2.0):
        policy = loss_policy(train, "focal", gamma)
        assert sentiment_loss(x, torch.tensor([2]), 0, policy).item() == pytest.approx(
            0.75**gamma * np.log(4)
        )


def test_confusion_empty():
    cm = matrix(np.array([1, 2, 2, 0]), np.array([2, 2, 0, 0]))
    r = diagnostics(cm)
    assert r["fp"] == r["fn"] == 1 and r["neutral"] == 0.5 and r["support"] == 2
    assert diagnostics(cm * 0)["neutral"] == 0
    with pytest.raises(ValueError):
        matrix(np.array([2]), np.array([4]))


def test_screen(tmp_path):
    base = dict(BASE, consistency_learning=True, sentiment_loss="weighted_ce")

    def evaluate(c):
        return dict(
            score=0.5 + c["consistency_weight"] / 100,
            neutral={"ce": 0.9, "sqrt_ce": 0.8}.get(c["sentiment_loss"], 0.7),
            negative=0.5 if c["sentiment_loss"] == "ce" else 0.6,
            missing=0.1 if c["consistency_weight"] == 3 else 0.0,
            flip=0.0,
        )

    cfg = screen(base, evaluate, tmp_path)
    check_pair(cfg)
    assert cfg["C4"]["sentiment_loss"] == "sqrt_ce"
    assert cfg["C4"]["consistency_weight"] == 2.5
    cfg["C4"]["learning_rate"] = 0.1
    with pytest.raises(ValueError):
        check_pair(cfg)


def test_paired():
    rows = [
        dict(model=m, seed=s, score=s + (m == "C4"))
        for m in ("C3", "C4")
        for s in SEEDS
    ]
    result = paired(rows, ("C3", "C4"))[0]
    assert result["low"] == result["high"] == 1 and result["wins"] == 5
    for invalid in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            paired(invalid, ("C3", "C4"))


def test_locked_replay_and_audit(tmp_path, monkeypatch):
    from research_reporting import metric_record
    from phobert_common.config import file_hash
    from robustness_benchmark import build

    for split in ("train", "dev", "test"):
        save(
            tmp_path / (split + ".json"),
            [
                dict(
                    comment="phòng tốt", text_label=["Room#Positive", "Service#Neutral"]
                )
            ],
        )
    test = tmp_path / "test.json"
    folder = tmp_path / "suite"
    build(test, folder, seed=1729, label_field="text_label")
    pins = tmp_path / "pins.json"
    save(
        pins,
        dict(
            source=file_hash(test),
            cases={
                c["name"]: c["sha256"]
                for c in read(folder / "manifest.json")["cases"]
                if c["kind"] != "clean"
            },
        ),
    )
    monkeypatch.setattr("vnscl_metrics.PINS", pins)
    c3 = dict(BASE, consistency_learning=True)
    configs = dict(
        C0=BASE, C1=BASE, C2=BASE, C3=c3, C4=dict(c3, consistency_weight=2.0)
    )

    def execute(cfg, seed, run, split, suite):
        if split == "dev":
            save(run / "run_config.json", dict(cfg, seed=seed, dev_only=True))
            (run / f"seed_{seed}_text_only_model.pth").write_bytes(b"checkpoint")

        def predict(source):
            truth = {a: [np.array([v])] for a, v in zip(ASPECTS, [0, 0, 3, 0, 2, 0])}
            return metric_record(truth, truth), truth, truth

        score_suite(run, suite, tmp_path, split, predict, 1, "text_label")

    paths = []
    for seed in SEEDS:
        args = argparse.Namespace(
            seed=seed,
            model=tmp_path,
            data_dir=tmp_path,
            output_root=tmp_path / "out",
            vncorenlp=tmp_path,
        )
        exp = Experiment(args)
        with patch.object(exp, "execute", side_effect=execute):
            exp.freeze(configs)
            exp.test()
        path = exp.root / "locked.json"
        paths.append(path)
        assert fixed_configs(path, exp.identity["data"]) == configs
        resumed = Experiment(args)
        with patch.object(
            resumed, "execute", side_effect=AssertionError("Repeated run")
        ):
            resumed.freeze(configs)
            resumed.test()
    aggregate(paths, tmp_path, tmp_path, configs, "test")
    assert "C4-C3" in (tmp_path / "report.md").read_text(encoding="utf8")
    run = read(paths[0])["lock"]["models"]["C0"][0]["run"]
    (Path(run) / "seed_0_text_only_model.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        aggregate(paths, tmp_path, tmp_path, configs, "test")
