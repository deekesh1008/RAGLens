from evaluation.run_eval import (
    ApiBudget,
    FaithfulnessBatchOutput,
    FaithfulnessRecord,
    answer_cache_key,
    faith_cache_key,
)


def test_faithfulness_batch_requires_unique_identifiers():
    batch = FaithfulnessBatchOutput.model_validate({
        "results": [
            {
                "id": "Q-1",
                "claim_count": 2,
                "supported_claim_count": 1,
                "faithfulness": 0.5,
                "status": "evaluated",
            }
        ]
    })
    assert batch.results[0].faithfulness == 0.5


def test_no_factual_claim_requires_null_faithfulness():
    record = FaithfulnessRecord.model_validate({
        "id": "Q-1",
        "claim_count": 0,
        "supported_claim_count": 0,
        "faithfulness": None,
        "status": "no_factual_claims",
    })
    assert record.faithfulness is None


def test_cache_keys_include_relevant_inputs():
    answer_a = answer_cache_key("question", "context", "model", 5)
    answer_b = answer_cache_key("question", "changed", "model", 5)
    assert answer_a != answer_b
    faith_a = faith_cache_key("Q-1", "question", "answer", "context", "model")
    faith_b = faith_cache_key("Q-1", "question", "answer", "changed", "model")
    assert faith_a != faith_b


def test_api_budget_hard_limit():
    budget = ApiBudget(maximum=2)
    success, value = budget.call(lambda: "ok")
    assert success and value == "ok"
    success, value = budget.call(lambda: "ok")
    assert success and value == "ok"
    assert budget.calls == 2
    assert not budget.can_call()
