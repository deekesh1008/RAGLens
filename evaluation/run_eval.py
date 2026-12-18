import argparse
import csv
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from groq import Groq
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.evaluation.metrics import retrieval_hit_rate
from app.rag.answer import generate_answer, normalize_citations
from app.rag.documents import load_documents, split_documents
from app.rag.vector_store import RagIndex


DATASET_PATH = ROOT / "evaluation" / "test_dataset.json"
CACHE_DIR = ROOT / "evaluation" / "cache"
ANSWER_CACHE = CACHE_DIR / "answers.json"
FAITH_CACHE = CACHE_DIR / "faithfulness.json"
CHECKPOINT = ROOT / "evaluation" / "run_checkpoint.json"
HARD_API_BUDGET = 75
BATCH_SIZE = 5


class FaithfulnessRecord(BaseModel):
    id: str
    claim_count: int = Field(ge=0)
    supported_claim_count: int = Field(ge=0)
    faithfulness: float | None = Field(default=None, ge=0, le=1)
    status: str


class FaithfulnessBatchOutput(BaseModel):
    results: list[FaithfulnessRecord]


def atomic_json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def hash_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def answer_cache_key(
    question: str,
    context: str,
    model: str,
    top_k: int,
) -> str:
    payload = json.dumps({
        "question": question,
        "context": context,
        "model": model,
        "top_k": top_k,
        "prompt": "raglens-grounded-answer-v1",
    }, sort_keys=True)
    return hash_key(payload)


def faith_cache_key(
    question_id: str,
    question: str,
    answer: str,
    context: str,
    model: str,
) -> str:
    payload = json.dumps({
        "id": question_id,
        "question": question,
        "answer": answer,
        "context": context,
        "model": model,
        "prompt": "raglens-batched-faithfulness-v1",
    }, sort_keys=True)
    return hash_key(payload)


class ApiBudget:
    def __init__(self, maximum: int = HARD_API_BUDGET):
        self.maximum = maximum
        self.calls = 0
        self.retries = 0
        self.answer_calls = 0
        self.faithfulness_calls = 0

    def can_call(self) -> bool:
        return self.calls < self.maximum

    def call(self, operation, category: str = "other") -> tuple[bool, object | None]:
        if not self.can_call():
            return False, None
        self.calls += 1
        if category == "answer":
            self.answer_calls += 1
        elif category == "faithfulness":
            self.faithfulness_calls += 1
        try:
            return True, operation()
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code in {500, 502, 503, 504} and self.calls < self.maximum:
                self.retries += 1
                self.calls += 1
                if category == "answer":
                    self.answer_calls += 1
                elif category == "faithfulness":
                    self.faithfulness_calls += 1
                try:
                    return True, operation()
                except Exception:
                    return False, exc
            return False, exc


def build_context(results) -> str:
    return "\n\n".join(
        f"[{document.metadata['document_id']}] {document.page_content}"
        for document, _ in results
    )


def judge_batch(
    settings,
    records: list[dict],
    budget: ApiBudget,
) -> tuple[dict[str, FaithfulnessRecord], list[str], object | None]:
    pending_cache = read_json(FAITH_CACHE, {})
    pending_ids: list[str] = []
    output: dict[str, FaithfulnessRecord] = {}

    batch_records = []
    for record in records:
        key = record["_faith_cache_key"]
        cached = pending_cache.get(key)
        if cached:
            try:
                parsed = FaithfulnessRecord.model_validate(cached)
                output[parsed.id] = parsed
            except Exception:
                pending_ids.append(record["id"])
        else:
            pending_ids.append(record["id"])

    uncached = [record for record in records if record["id"] in pending_ids]
    if not uncached:
        return output, [], None

    payload = [
        {
            "id": record["id"],
            "question": record["question"],
            "answer": record["_answer"],
            "retrieved_context": record["_context"],
        }
        for record in uncached
    ]
    prompt = (
        "For each record, extract all factual claims in the answer and verify "
        "each claim against that record's retrieved_context only.\n"
        "Do not use external knowledge. Return JSON with exactly this shape:\n"
        "{\"results\":[{\"id\":\"record-id\",\"claim_count\":<number>,"
        "\"supported_claim_count\":<number>,\"faithfulness\":<0-to-1-or-null>,"
        "\"status\":\"evaluated|no_factual_claims|abstention\"}]}\n"
        "claim_count is the total factual claims. supported_claim_count is the "
        "number supported by retrieved_context. Faithfulness is "
        "supported_claim_count divided by claim_count. Use null and "
        "status=no_factual_claims for an answer with no factual claims. Use "
        "status=abstention for an explicit insufficiency abstention. Never give "
        "null or failed records a perfect score.\n\n"
        "Records:\n" + json.dumps(payload, ensure_ascii=False)
    )

    client = Groq(api_key=settings.groq_api_key, timeout=settings.api_timeout_seconds)

    def operation():
        completion = client.chat.completions.create(
            model=settings.groq_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a strict evidence judge."},
                {"role": "user", "content": prompt},
            ],
        )
        return json.loads(completion.choices[0].message.content or "{}")

    success, result = budget.call(operation, "faithfulness")
    if not success:
        return output, pending_ids, result

    try:
        parsed = FaithfulnessBatchOutput.model_validate(result)
    except Exception as exc:
        return output, pending_ids, exc

    returned_ids = {item.id for item in parsed.results}
    expected_ids = {record["id"] for record in uncached}
    if not returned_ids or not returned_ids.issubset(expected_ids):
        return output, pending_ids, ValueError("Judge returned invalid record identifiers")
    if len(returned_ids) != len(parsed.results):
        return output, pending_ids, ValueError("Judge returned duplicate record identifiers")

    for item in parsed.results:
        record = next(record for record in uncached if record["id"] == item.id)
        if item.status not in {"evaluated", "no_factual_claims", "abstention"}:
            continue
        if item.status == "evaluated":
            if item.claim_count <= 0 or item.supported_claim_count > item.claim_count:
                continue
            if item.faithfulness is not None:
                computed = item.supported_claim_count / item.claim_count
                if abs(computed - item.faithfulness) > 0.02:
                    continue
        elif item.faithfulness is not None:
            continue

        key = record["_faith_cache_key"]
        pending_cache[key] = item.model_dump()
        output[item.id] = item

    atomic_json_write(FAITH_CACHE, pending_cache)
    incomplete = [record_id for record_id in pending_ids if record_id not in output]
    return output, incomplete, None


def split_records(records: Iterable[dict], split: str) -> list[dict]:
    records = list(records)
    if split in {"development", "held_out"}:
        return [record for record in records if record["split"] == split]
    return records


def run_experiment(
    dataset_name: str = "all",
    run_id: str | None = None,
    limit: int | None = None,
    resume: bool = True,
    maximum_api_calls: int = HARD_API_BUDGET,
) -> dict:
    settings = get_settings()
    run_identifier = run_id or uuid.uuid4().hex
    records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    records = split_records(records, dataset_name)
    if limit is not None:
        records = records[:limit]

    rag_index = RagIndex(settings.embedding_model, settings.vector_store_dir)
    if not rag_index.load():
        documents = load_documents(settings.document_dir)
        chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
        rag_index.build(chunks)

    answer_cache = read_json(ANSWER_CACHE, {})
    checkpoint = read_json(CHECKPOINT, {})
    completed = checkpoint.get("details", []) if resume else []
    details_by_id = {item["id"]: item for item in completed}
    retrieved_by_id: dict[str, list[str]] = {}
    answer_api_calls = 0
    faith_api_calls = 0
    budget = ApiBudget(maximum=maximum_api_calls)

    details: list[dict] = []
    for record in records:
        retrieved_ids: list[str] = []
        answer = ""
        context = ""
        try:
            results = rag_index.similarity_search_with_score(
                record["question"], settings.top_k
            )
            retrieved_ids = list(dict.fromkeys(
                str(document.metadata["document_id"]) for document, _ in results
            ))
            retrieved_by_id[record["id"]] = retrieved_ids
            context = build_context(results)

            if record["id"] in details_by_id:
                previous = details_by_id[record["id"]]
                if (
                    resume
                    and previous.get("retrieved_context") == context
                    and previous.get("model") == settings.groq_model
                    and previous.get("top_k") == settings.top_k
                ):
                    details.append(previous)
                    continue

            key = answer_cache_key(
                record["question"], context, settings.groq_model, settings.top_k
            )
            cached = answer_cache.get(key)
            if cached and cached.get("answer"):
                answer = cached["answer"]
            else:
                def answer_operation():
                    return generate_answer(settings, record["question"], results)

                success, generated = budget.call(answer_operation, "answer")
                if not success:
                    raise generated
                answer_api_calls = budget.answer_calls
                answer = generated.answer
                answer_cache[key] = {
                    "answer": answer,
                    "context": context,
                    "question": record["question"],
                    "model": settings.groq_model,
                    "top_k": settings.top_k,
                }
                atomic_json_write(ANSWER_CACHE, answer_cache)

            answer, _ = normalize_citations(answer, retrieved_ids)
            if cached and cached.get("answer") != answer:
                answer_cache[key] = {
                    "answer": answer,
                    "context": context,
                    "question": record["question"],
                    "model": settings.groq_model,
                    "top_k": settings.top_k,
                }
                atomic_json_write(ANSWER_CACHE, answer_cache)

            detail = {
                "id": record["id"],
                "question": record["question"],
                "answer": answer,
                "expected_answer": record["expected_answer"],
                "retrieved_context": context,
                "retrieved_document_ids": retrieved_ids,
                "faithfulness": None,
                "faithfulness_status": "pending",
                "model": settings.groq_model,
                "top_k": settings.top_k,
            }
            details.append(detail)
        except Exception as exc:
            detail = {
                "id": record["id"],
                "question": record["question"],
                "answer": answer,
                "expected_answer": record["expected_answer"],
                "retrieved_context": context,
                "retrieved_document_ids": retrieved_ids,
                "faithfulness": None,
                "faithfulness_status": "answer_generation_failed",
                "error": str(exc),
            }
            details.append(detail)
            retrieved_by_id[record["id"]] = retrieved_ids

        atomic_json_write(CHECKPOINT, {
            "run_id": run_identifier,
            "dataset": dataset_name,
            "details": details,
            "api_calls": budget.calls,
        })

    batched = [
        {
            **record,
            "_answer": detail["answer"],
            "_context": detail["retrieved_context"],
            "_faith_cache_key": faith_cache_key(
                record["id"],
                record["question"],
                detail["answer"],
                detail["retrieved_context"],
                settings.groq_model,
            ),
        }
        for record in records
        for detail in details
        if record["id"] == detail["id"]
        and detail["faithfulness_status"] == "pending"
        and detail["answer"].strip()
    ]

    for start in range(0, len(batched), BATCH_SIZE):
        batch = batched[start:start + BATCH_SIZE]
        output, incomplete, error = judge_batch(settings, batch, budget)
        if output:
            faith_api_calls += 1 if any("_faith_cache_key" in record for record in batch) else 0
        for item in batch:
            detail = next(detail for detail in details if detail["id"] == item["id"])
            judged = output.get(item["id"])
            if judged:
                detail["faithfulness"] = judged.faithfulness
                detail["faithfulness_status"] = judged.status
                detail["claim_count"] = judged.claim_count
                detail["supported_claim_count"] = judged.supported_claim_count
            else:
                detail["faithfulness_status"] = "incomplete"
                detail["error"] = str(error) if error else "Judge result missing"

        atomic_json_write(CHECKPOINT, {
            "run_id": run_identifier,
            "dataset": dataset_name,
            "details": details,
            "api_calls": budget.calls,
        })

        if not budget.can_call():
            break

    faithfulness_scores = [
        detail["faithfulness"]
        for detail in details
        if isinstance(detail["faithfulness"], (int, float))
    ]
    answer_generation_failed = sum(
        1 for detail in details
        if detail["faithfulness_status"] == "answer_generation_failed"
    )
    incomplete = sum(
        1 for detail in details
        if detail["faithfulness_status"] in {"pending", "incomplete"}
    )

    result = {
        "run_id": run_identifier,
        "dataset": dataset_name,
        "num_evaluated_questions": len(records),
        "retrieval_hit_rate": retrieval_hit_rate(records, retrieved_by_id),
        "faithfulness": (
            sum(faithfulness_scores) / len(faithfulness_scores)
            if faithfulness_scores else None
        ),
        "faithfulness_evaluated_count": len(faithfulness_scores),
        "faithfulness_coverage": (
            len(faithfulness_scores) / len(records) if records else 0.0
        ),
        "answer_api_calls": budget.answer_calls,
        "faithfulness_api_calls": budget.faithfulness_calls,
        "api_calls": budget.calls,
        "api_budget": maximum_api_calls,
        "failed_evaluation_count": answer_generation_failed,
        "incomplete_evaluation_count": incomplete,
        "details": details,
    }
    atomic_json_write(CHECKPOINT, {
        "run_id": result["run_id"],
        "dataset": dataset_name,
        "details": details,
        "api_calls": result["api_calls"],
        "complete": incomplete == 0,
    })
    return result


def write_aggregate(results: list[dict]) -> None:
    evaluation_dir = ROOT / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_write(evaluation_dir / "results.json", {"results": results})

    columns = [
        "run_id", "dataset", "num_evaluated_questions",
        "retrieval_hit_rate", "faithfulness", "faithfulness_coverage",
        "answer_api_calls", "faithfulness_api_calls", "api_calls",
        "failed_evaluation_count", "incomplete_evaluation_count",
    ]
    with (evaluation_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({column: result[column] for column in columns})

    lines = [
        "# RAGLens Evaluation Results",
        "",
        "| Run | Dataset | Questions | Hit-rate | Faithfulness | Coverage | Answer calls | Judge calls | Total API calls | Failed | Incomplete |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['run_id']} | {result['dataset']} | "
            f"{result['num_evaluated_questions']} | "
            f"{result['retrieval_hit_rate']:.3f} | "
            f"{result['faithfulness'] if result['faithfulness'] is not None else 'N/A'} | "
            f"{result['faithfulness_coverage']:.3f} | "
            f"{result['answer_api_calls']} | "
            f"{result['faithfulness_api_calls']} | "
            f"{result['api_calls']} | "
            f"{result['failed_evaluation_count']} | "
            f"{result['incomplete_evaluation_count']} |"
        )
    (evaluation_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run efficient RAGLens retrieval and faithfulness evaluation."
    )
    parser.add_argument(
        "--dataset",
        choices=["development", "held_out", "test", "all"],
        default="all",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-api-calls", type=int, default=HARD_API_BUDGET)
    args = parser.parse_args()
    result = run_experiment(
        args.dataset,
        limit=args.limit,
        resume=not args.no_resume,
        maximum_api_calls=args.max_api_calls,
    )
    write_aggregate([result])
    print(json.dumps({
        "dataset": result["dataset"],
        "num_evaluated_questions": result["num_evaluated_questions"],
        "retrieval_hit_rate": result["retrieval_hit_rate"],
        "faithfulness": result["faithfulness"],
        "faithfulness_coverage": result["faithfulness_coverage"],
        "api_calls": result["api_calls"],
        "answer_api_calls": result["answer_api_calls"],
        "faithfulness_api_calls": result["faithfulness_api_calls"],
        "failed_evaluation_count": result["failed_evaluation_count"],
        "incomplete_evaluation_count": result["incomplete_evaluation_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
