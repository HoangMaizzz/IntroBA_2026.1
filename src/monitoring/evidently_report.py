"""Write an Evidently drift report with the 0.4 to 0.6 API or its 0.7 legacy path."""

from pathlib import Path

import pandas as pd


def write_drift_report(reference: pd.DataFrame, current: pd.DataFrame, out_html: Path,
                       numerical: list[str], categorical: list[str], prediction: str | None = None) -> str:
    try:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report
    except ImportError:
        from evidently.metric_preset import DataDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report

    columns = [*numerical, *categorical]
    mapping = ColumnMapping(prediction=prediction, numerical_features=numerical, categorical_features=categorical)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference[columns].copy(), current_data=current[columns].copy(), column_mapping=mapping)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_html))
    return str(out_html)
