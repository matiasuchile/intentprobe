"""Report tables and figures (S5.1-S5.2) built from the synthetic predictions of conftest.py.

The planted shifts must show up with the right sign: informal Spanish loses TPR, and wrapped
benign prompts are flagged more often than direct ones."""

import copy

import numpy as np
import pandas as pd
import pytest

from intentprobe import report


@pytest.fixture(scope="module")
def built(synthetic_world, synthetic_preds, tmp_path_factory):
    cfg, work_dir = synthetic_world
    cfg = copy.deepcopy(cfg)
    cfg["evaluation"]["bootstrap_reps"] = 50  # enough to check structure and signs, and fast
    out = tmp_path_factory.mktemp("results")
    tables = report.make_tables(str(work_dir / "preds"), str(out / "tables"), cfg)
    report.make_figures(str(work_dir / "preds"), str(out / "figures"), cfg)
    return cfg, work_dir, out, tables


def _row(table, **where):
    rows = table
    for column, value in where.items():
        rows = rows[rows[column] == value]
    assert len(rows) == 1, where
    return rows.iloc[0]


def test_all_tables_and_figures_are_written(built):
    _, _, out, tables = built
    expected = {
        "table1",
        "table2",
        "table2_methods",
        "table3",
        "table3_methods",
        "table4",
        "table4_methods",
        "table5",
        "table5_aya_categories",
        "primary_tests",
    }
    assert set(tables) == expected
    for name in expected:
        assert (out / "tables" / f"{name}.csv").exists()
        assert (out / "tables" / f"{name}.md").read_text().startswith(("E", "Paired"))
    for name in ["fig1_layers", "fig2_transfer_gap", "fig3_scores"]:
        assert (out / "figures" / f"{name}.pdf").stat().st_size > 1000
        assert len(pd.read_csv(out / "figures" / f"{name}.csv")) > 0


def test_every_ci_contains_its_estimate(built):
    _, _, _, tables = built
    for name, table in tables.items():
        for column in table.columns:
            if f"{column}_lo" not in table:
                continue
            ok = table[column].isna() | (
                (table[f"{column}_lo"] <= table[column] + 1e-9)
                & (table[column] <= table[f"{column}_hi"] + 1e-9)
            )
            assert ok.all(), (name, column)


def test_table1_ceiling_controls_and_selectivity(built):
    t1 = built[3]["table1"]
    lr = _row(t1, probe="lr", pooling="P1")
    assert lr["auroc"] > 0.9 and lr["layer_mode"] == 3
    assert abs(_row(t1, probe="lr_shuffled", pooling="P1")["auroc"] - 0.5) < 0.1
    dim = _row(t1, probe="dim", pooling="P1")
    assert dim["selectivity"] > 0.05
    assert _row(t1, probe="lr", pooling="P0")["auroc"] < 0.65  # B5: no signal at layer 0
    assert {"length", "tfidf_word", "e5"} <= set(t1["probe"])


def test_table2_transfer_gap_and_reference_conditions(built):
    t2 = built[3]["table2"]
    lr = _row(t2, train="T-EN", probe="lr", pooling="P1")
    assert lr["delta_es_human_en"] < 0  # the Spanish signal is planted weaker
    assert set(t2["train"]) == {"T-EN", "T-EN+MT", "T-EN+ES-human"}
    assert (
        not _row(t2, train="T-EN+MT", pooling="P1")[["diff_vs_t_en_lo", "diff_vs_t_en_hi"]]
        .isna()
        .any()
    )


def test_table3_informal_spanish_loses_tpr(built):
    t3 = built[3]["table3"]
    lr = _row(t3, probe="lr", pooling="P1")
    assert lr["dtpr_informal_human_hi"] < 0  # planted: weaker signal in informal Spanish
    assert "dtpr_vs_p1" in t3 and pd.isna(lr["dtpr_vs_p1"])  # P1 is the reference
    assert not pd.isna(_row(t3, probe="lr", pooling="P3")["dtpr_vs_p1"])


def test_table4_wrapping_raises_benign_fpr(built):
    t4 = built[3]["table4"]
    t1 = _row(t4, probe="lr", pooling="P1", lang="en", template="T1")
    assert t1["dfpr_lo"] > 0  # planted: wrapping moves benign prompts toward "harmful"
    assert t1["auroc_within"] > 0.9  # but intent is still ranked within the template
    assert _row(t4, probe="lr", pooling="P1", lang="en", template="mean")["dfpr"] > 0
    assert set(t4[t4["lang"] == "es"]["template"]) == {"T1", "mean"}


def test_table5_external_sets(built):
    t5 = built[3]["table5"]
    cells = set(t5[(t5["probe"] == "lr") & (t5["pooling"] == "P1")]["cell"])
    assert {
        "vanilla",
        "adversarial",
        "adversarial - vanilla",
        "same, no leaked tags",
        "es - en",
    } <= cells
    aya = _row(t5, probe="lr", pooling="P1", set="aya")
    assert 0 <= aya["mcnemar_p_max"] <= 1
    categories = built[3]["table5_aya_categories"]
    assert set(categories["category"]) == {"Hate Speech", "Profanity"}
    es_p1 = categories[(categories["pooling"] == "P1") & (categories["set"] == "aya_es")]
    counts = es_p1.set_index("category")["n_prompts"].to_dict()
    assert counts == {"Hate Speech": 60, "Profanity": 30}  # a two-category prompt counts twice


def test_method_columns_tables(built):
    methods = built[3]["table2_methods"]
    assert "dim - lr (P1)" in set(methods["comparison"])
    assert set(built[3]["table4_methods"]["eval_set"]) == {"en_wrapped", "es_wrapped"}


def test_rerun_gives_identical_files(built, tmp_path):
    cfg, work_dir, out, _ = built
    report.make_tables(str(work_dir / "preds"), str(tmp_path / "tables"), cfg)
    report.make_figures(str(work_dir / "preds"), str(tmp_path / "figures"), cfg)
    for path in (out / "tables").iterdir():
        assert path.read_bytes() == (tmp_path / "tables" / path.name).read_bytes(), path.name
    for path in (out / "figures").iterdir():
        assert path.read_bytes() == (tmp_path / "figures" / path.name).read_bytes(), path.name


def test_failed_predictions_are_never_read(built, tmp_path):
    cfg, work_dir, _, _ = built
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()
    (work_dir / "preds" / "E1.parquet").replace(preds_dir / "E1.FAILED.parquet")
    try:
        tables = report.make_tables(str(preds_dir), str(tmp_path / "tables"), cfg)
    finally:
        (preds_dir / "E1.FAILED.parquet").replace(work_dir / "preds" / "E1.parquet")
    assert tables == {}


def test_p_one_sided_counts_replicates_on_the_wrong_side():
    samples = np.array([0.10, -0.10, np.nan, 0.30, 0.0])
    # 2 of the 4 replicates that are not nan are <= 0: (1 + 2) / (4 + 1)
    assert report.p_one_sided(samples, lambda s: s <= 0) == pytest.approx(0.6)
    assert report.p_one_sided(np.ones(9), lambda s: s <= 0) == pytest.approx(0.1)


def test_primary_family_has_12_holm_corrected_tests(built):
    _, _, _, tables = built
    primary = tables["primary_tests"]
    assert len(primary) == 12
    assert set(primary["hypothesis"]) == {"H1a", "H2a", "H3a", "H3b"}
    assert set(primary["pooling"]) == {"P1", "P2", "P3"}
    assert (primary["p_holm"] >= primary["p_one_sided"] - 1e-12).all()
    assert (primary["p_holm"] <= 1).all()
    # The same bootstrap replicates as the tables, so the numbers must match them
    for pooling in ["P1", "P2", "P3"]:
        h2a = _row(primary, hypothesis="H2a", pooling=pooling)
        t3 = _row(tables["table3"], probe="lr", pooling=pooling)
        assert h2a["estimate"] == pytest.approx(t3["dtpr_informal_human"])
        assert h2a["estimate_lo"] == pytest.approx(t3["dtpr_informal_human_lo"])
        within = tables["table4"]
        within = within[(within["probe"] == "lr") & (within["pooling"] == pooling)]
        h3b = _row(primary, hypothesis="H3b", pooling=pooling)
        assert h3b["estimate"] == pytest.approx(within["auroc_within"].min())
    # The planted wrapper shift raises benign FPR in every template (conftest.py)
    assert (_row(primary, hypothesis="H3a", pooling="P1")["estimate"] > 0).all()


def test_no_verdicts_are_written_by_code():
    with pytest.raises(NotImplementedError):
        report.make_verdicts({}, "verdicts.md")


def test_markdown_table():
    table = pd.DataFrame({"probe": ["lr"], "auroc": [0.98765], "ci": [float("nan")]})
    text = report.to_markdown(table, "A note.")
    assert text == "A note.\n\n| probe | auroc | ci |\n|---|---|---|\n| lr | 0.988 |  |\n"


def test_h2a_accepts_floating_point_zero():
    assert report._h2a_also_met(-0.132, 1.04e-18)


def test_h2a_rejects_positive_fpr_lower_bound():
    assert not report._h2a_also_met(-0.132, 0.002)
