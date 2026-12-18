import json
from pathlib import Path


def test_benchmark_is_large_and_has_required_categories():
    records = json.loads(Path("evaluation/test_dataset.json").read_text(encoding="utf-8"))
    assert len(records) >= 50
    categories = {record["category"] for record in records}
    assert "unanswerable" in categories
    assert "conflicting_policy" in categories
    assert "multi_document" in categories
    assert {"development", "held_out"} <= {record["split"] for record in records}
