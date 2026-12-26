import json
from pathlib import Path

from src.data.build_data_dictionary import COLUMN_SPECS, write_markdown_dictionary
from src.data.generate_synthetic import P


def test_dictionary_covers_the_dataset_and_is_up_to_date(tmp_path):
    summary = json.loads(Path("reports/synthetic_generation_summary.json").read_text(encoding="utf-8"))
    assert [row["column_name"] for row in COLUMN_SPECS] == summary["enriched_columns"]
    write_markdown_dictionary(str(tmp_path / "dictionary.md"))
    assert (tmp_path / "dictionary.md").read_text(encoding="utf-8") == \
        Path("docs/data_dictionary.md").read_text(encoding="utf-8")


def test_dictionary_states_the_generator_parameters():
    text = {row["column_name"]: row["generation_logic_and_assumptions"] for row in COLUMN_SPECS}
    assert f"{P['ip_country_diff'][0]:.0%}" in text["ip_country"]
    assert f"{P['velocity_p_failed'][0]:.0%}" in text["failed_payment_attempts_24h"]
