import json
from pathlib import Path

import pandas as pd

from prunequest.reporting import ReportGenerator


def test_report_links_only_plots_generated_for_this_run(tmp_path):
    reporter = ReportGenerator(str(tmp_path))
    df = pd.DataFrame(
        [{"status": "baseline", "accuracy": 0.8, "params_after": 1_000_000, "param_retention_pct": 100.0}]
    )
    stale_plot = tmp_path / "plots" / "vram_vs_parameters.png"
    stale_plot.touch()

    plots = reporter.generate_plots(df)
    missing_plot = tmp_path / "plots" / "throughput_vs_parameters.png"
    plots["throughput_vs_parameters"] = str(missing_plot)
    report = Path(reporter.generate_report(pd.DataFrame(), {"status": "completed"}, plots)).read_text(encoding="utf-8")

    assert report.count("![") == 3
    assert "![Pareto Frontier](plots/pareto_frontier.png)" in report
    assert "![Accuracy vs Parameters](plots/accuracy_vs_parameters.png)" in report
    assert "![Accuracy vs Pruning Pct](plots/accuracy_vs_pruning_pct.png)" in report
    assert "throughput_vs_parameters.png" not in report
    assert "vram_vs_parameters.png" not in report
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == {"status": "completed"}


def test_empty_run_omits_visualizations(tmp_path):
    reporter = ReportGenerator(str(tmp_path))
    report = Path(reporter.generate_report(pd.DataFrame(), {}, {})).read_text(encoding="utf-8")
    assert "## Visualizations" not in report
    assert "![" not in report
