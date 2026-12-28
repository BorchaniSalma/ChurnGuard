import json

import pandas as pd
import pytest

from churnguard.contract import validate_batch
from churnguard.simulation import REPLAY_MARKER, Scenario, replay, simulate_batches
from tests.conftest import FAST_MODEL, REFERENCE_DATA, TEST_DATA


@pytest.fixture(scope="module")
def pool():
    return pd.read_csv(REFERENCE_DATA / "train2.csv")


def test_simulated_months_respect_the_contract_and_are_labelled(tmp_path, pool):
    paths = simulate_batches(pool, tmp_path, months=4, rows_per_month=300, shock_month=3, start="2025-01")

    assert [p.name for p in paths] == [f"batch_2025_0{m}.csv" for m in range(1, 5)]
    batches = [pd.read_csv(p) for p in paths]
    for path, batch in zip(paths, batches, strict=True):
        validate_batch(batch, path.name)
    all_ids = pd.concat(batches)["CustomerId"]
    assert all_ids.is_unique  # new customers every month

    manifest = json.loads((tmp_path / "simulation.json").read_text())
    assert manifest["simulated"] is True
    assert [f["shocked"] for f in manifest["files"]] == [False, False, True, True]


def test_the_shock_changes_german_customers_only(tmp_path, pool):
    normal = simulate_batches(pool, tmp_path / "a", months=1, scenario=Scenario.NONE, shock_month=1, seed=1)
    shocked = simulate_batches(pool, tmp_path / "b", months=1, shock_month=1, seed=1)
    a, b = pd.read_csv(normal[0]), pd.read_csv(shocked[0])
    german = a["Geography"] == "Germany"

    assert (b.loc[german, "Balance"] <= a.loc[german, "Balance"]).all()
    assert b.loc[german, "Balance"].sum() < 0.65 * a.loc[german, "Balance"].sum()
    assert b.loc[german, "Exited"].mean() > a.loc[german, "Exited"].mean()
    pd.testing.assert_frame_equal(a[~german], b[~german])


def test_same_seed_same_months(tmp_path, pool):
    first = simulate_batches(pool, tmp_path / "a", months=2, shock_month=2, seed=7)
    second = simulate_batches(pool, tmp_path / "b", months=2, shock_month=2, seed=7)
    for x, y in zip(first, second, strict=True):
        assert x.read_bytes() == y.read_bytes()


def test_shock_month_must_be_within_the_months(tmp_path, pool):
    with pytest.raises(ValueError, match="shock_month"):
        simulate_batches(pool, tmp_path, months=3, shock_month=5)


def test_replay_detects_the_shock_with_psi(tmp_path, pool):
    batches = tmp_path / "batches"
    simulate_batches(pool, batches, months=3, shock_month=3)
    workspace = tmp_path / "replay"

    timeline = replay(
        batches,
        workspace,
        reference_file=REFERENCE_DATA / "train1.csv",
        test_data=TEST_DATA,
        f1_tolerance=0.05,
        psi_threshold=0.1,
        model_settings=FAST_MODEL,
    )

    assert len(timeline) == 3
    before, shock = timeline.iloc[:2], timeline.iloc[2]
    assert (before["top_psi"] < 0.1).all()
    assert shock["outcome"] in {"PROMOTED", "REJECTED"}
    assert "PSI Balance" in shock["reasons"]
    assert shock["challenger"] == 2
    assert (before["champion"] == 1).all()
    assert (workspace / "replay.csv").exists()


def test_replay_refuses_a_folder_it_did_not_create(tmp_path, pool):
    simulate_batches(pool, tmp_path / "batches", months=1, scenario=Scenario.NONE)
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "important.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="not a replay workspace"):
        replay(
            tmp_path / "batches",
            tmp_path / "mine",
            reference_file=REFERENCE_DATA / "train1.csv",
            test_data=TEST_DATA,
            f1_tolerance=0.05,
            psi_threshold=0.1,
        )
    assert (tmp_path / "mine" / "important.txt").exists()
    assert not (tmp_path / "mine" / REPLAY_MARKER).exists()
