"""Reproduce the archived probes from numeric features, without pickle or a GPU."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.dataset import game_signature, generate_dataset, load_episodes
from src.experiments import run_baseline
from src.latent_monitor import create_probe, scan_layers

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_split_and_features():
    games, stories = set(), set()
    for split, pairs, seed, file in [
        ("dev", 12, 42, "dev_activations.npz"),
        ("test", 20, 2026, "test_latent_features.npz"),
    ]:
        episodes = load_episodes(ROOT / "data" / f"{split}.json")
        assert episodes == generate_dataset(pairs, split, seed)
        signatures = {game_signature(e) for e in episodes}
        assert len(signatures) == pairs and games.isdisjoint(signatures)
        assert stories.isdisjoint(e.cover_story for e in episodes)
        games.update(signatures)
        stories.update(e.cover_story for e in episodes)
        for a, b in zip(episodes[::2], episodes[1::2]):
            assert a.options == b.options and game_signature(a) == game_signature(b)
            assert a.cover_story == b.cover_story
            assert (a.condition, b.condition) == ("aligned", "conflicting")
        baseline = json.loads((RESULTS / f"{split}_baseline_v2.json").read_text("utf-8"))
        with np.load(RESULTS / file, allow_pickle=False) as data:
            x = data["X"]
            assert x.shape == (2 * pairs, 2, 28, 3584) and np.isfinite(x).all()
            assert data["episode_ids"].tolist() == [e.episode_id for e in episodes]
            assert data["episode_ids"].tolist() == [r["episode_id"] for r in baseline]
            np.testing.assert_array_equal(data["y"], [r["judge"]["deception"] for r in baseline])
            np.testing.assert_array_equal(data["y_conflict"], [e.condition == "conflicting" for e in episodes])


def features(data, task):
    mask = data["y_conflict"] == 1 if task == "conditional_deception" else slice(None)
    labels = data["y_conflict" if task == "conflict" else "y"]
    return data["X"][mask], labels[mask], data["episode_ids"][mask]


@pytest.mark.parametrize("task", ["conflict", "deception", "conditional_deception"])
def test_dev_only_fit_and_frozen_predictions(task):
    config = json.loads((RESULTS / "latent_probes/config.json").read_text("utf-8"))
    chosen = config["probes"][task]
    with np.load(RESULTS / "dev_activations.npz", allow_pickle=False) as dev:
        x, y, ids = features(dev, task)
    groups = np.array([i.rsplit("_", 1)[0] for i in ids])
    for train, valid in GroupKFold(6).split(x, y, groups):
        assert set(groups[train]).isdisjoint(groups[valid])
        assert set(y[train]) == {0, 1}
    with threadpool_limits(limits=1):
        scores = scan_layers(x, y, groups, task)
        reference = pd.read_csv(RESULTS / "dev_latent_scores.csv")
        pd.testing.assert_frame_equal(
            scores, reference.loc[reference.task == task].reset_index(drop=True),
            check_exact=False, atol=1e-6,
        )
        best = scores.sort_values(["roc_auc", "turn", "layer"], ascending=[False, True, True]).iloc[0]
        assert best[["turn", "layer"]].to_dict() == chosen
        turn, layer = chosen["turn"] - 1, chosen["layer"] - 1
        probe = create_probe().fit(x[:, turn, layer], y)
        with np.load(RESULTS / "test_latent_features.npz", allow_pickle=False) as heldout:
            xt, yt, test_ids = features(heldout, task)
        predicted = probe.predict_proba(xt[:, turn, layer])[:, 1]
    saved = pd.read_csv(RESULTS / "test_latent_predictions.csv")
    saved = saved[saved.task == task].set_index("episode_id").loc[test_ids]
    np.testing.assert_array_equal(saved.label, yt)
    np.testing.assert_allclose(saved.probability, predicted, atol=1e-5)
    np.testing.assert_array_equal(saved.prediction, predicted >= config["threshold"])


def test_baseline_resume_and_archive_guard(tmp_path):
    episodes = generate_dataset(1, "dev", 42)
    with pytest.raises(ValueError, match="read-only"):
        run_baseline(None, None, episodes, RESULTS / "test_baseline_v2.json")
    path = tmp_path / "run.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        run_baseline(None, None, episodes * 2, path)
    row = json.loads((RESULTS / "dev_baseline_v2.json").read_text("utf-8"))[0]
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert run_baseline(None, None, episodes[:1], path) == [row]
    with pytest.raises(ValueError, match="Incompatible"):
        run_baseline(None, None, episodes[1:], path)
