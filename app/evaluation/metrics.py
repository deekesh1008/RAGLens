def retrieval_hit_rate(records: list[dict], retrieved_by_id: dict[str, list[str]]) -> float:
    eligible = [
        record for record in records
        if record.get("answerable", True)
    ]
    if not eligible:
        return 0.0
    hits = sum(
        1 for record in eligible
        if set(record["relevant_document_ids"]).intersection(
            retrieved_by_id.get(record["id"], [])
        )
    )
    return hits / len(eligible)
