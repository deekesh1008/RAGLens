# RAGLens Failure Analysis

## Scope

This project evaluates retrieval hit-rate and answer faithfulness over the existing synthetic corporate-policy dataset. This is one page of observed failures and limitations; it does not report removed metrics.

## Observed failures

The latest complete rerun processed all 53 records. It measured retrieval hit-rate as 1.000 and answer faithfulness as 0.881609 (approximately 0.882), with 7 failed evaluations.

The first run of the older judge implementation failed all 53 records because Pydantic validation rejected object-shaped claim and supported arrays. The evaluator subsequently was updated to support batched and normalized judge output. The remaining 7 failures in the latest run were Groq HTTP 429 responses after the model reached its daily requests-per-day limit.

## Verified causes

- Retrieval succeeded for all 53 records, with at least one expected relevant document retrieved in the recorded hit-rate of 1.000.
- The current result table records 46 successful faithfulness evaluations and 7 failed evaluations.
- The 7 failures are HTTP 429 quota errors for the configured Groq model; the service reports the daily 100-request limit as exhausted.
- The original judge schema was too strict for object-shaped JSON variants. The runner now normalizes or batches judge output before applying Pydantic validation.
- The Groq API remains a network and credential dependency. Missing credentials or exhausted quota prevent those records from receiving a faithfulness score.

## Remaining limitations

- Retrieval hit-rate is measured only for answerable records.
- Faithfulness is a structured judge using the retrieved context, not a substitute for human review.
- The benchmark is synthetic and small.
- A zero or missing faithfulness value can represent failed judging or an answer with no supported claims; the failed count makes external API failures explicit.
- A valid Groq key and available API quota are required for end-to-end answer and faithfulness evaluation.

## Re-run command

```powershell
Copy-Item .env.example .env
# Set GROQ_API_KEY in .env
.\venv\Scripts\python.exe evaluation/run_eval.py
```
