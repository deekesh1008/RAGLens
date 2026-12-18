from app.evaluation.metrics import retrieval_hit_rate


def test_hit_rate_excludes_unanswerable_records():
    records = [
        {"id": "a", "answerable": True, "relevant_document_ids": ["POL-1"]},
        {"id": "b", "answerable": True, "relevant_document_ids": ["POL-2"]},
        {"id": "u", "answerable": False, "relevant_document_ids": []},
    ]
    retrieved = {"a": ["POL-1"], "b": ["POL-9"], "u": ["POL-9"]}
    assert retrieval_hit_rate(records, retrieved) == 0.5


