import os

import requests
import streamlit as st


API_URL = os.getenv("RAGLENS_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="RAGLens", layout="wide")
st.title("RAGLens")

st.header("RAG Question Answering")

if "messages" not in st.session_state:
    st.session_state.messages = []

top_left, top_right = st.columns([5, 1])
with top_right:
    if st.button("New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask RAGLens")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.messages[-7:-1]
        ]
        response = requests.post(
            f"{API_URL}/ask",
            json={
                "question": question,
                "conversation_history": history,
            },
            timeout=45,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["answer"]
        citations = data.get("citations", [])
        if citations:
            answer = answer.rstrip()
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 429:
            detail = exc.response.json().get("detail", "Groq request limit reached.")
        elif status == 503:
            detail = exc.response.json().get("detail", "Vector index is not loaded.")
        else:
            detail = exc.response.text if exc.response is not None else str(exc)
        with st.chat_message("assistant"):
            st.error(detail)
        st.session_state.messages.append({"role": "assistant", "content": detail})
    except requests.RequestException as exc:
        detail = f"Could not reach RAGLens API: {exc}"
        with st.chat_message("assistant"):
            st.error(detail)
        st.session_state.messages.append({"role": "assistant", "content": detail})

st.header("Evaluation Results")
if st.button("Run evaluation"):
    try:
        response = requests.post(f"{API_URL}/evaluate", timeout=600)
        response.raise_for_status()
        result = response.json()
        st.metric("Overall answer faithfulness", f"{result['faithfulness']:.3f}")
        st.metric("Overall retrieval hit-rate", f"{result['retrieval_hit_rate']:.3f}")
        if result["failed_evaluation_count"]:
            st.warning(
                f"{result['failed_evaluation_count']} evaluation item(s) failed."
            )
    except requests.RequestException as exc:
        st.error(f"Could not run evaluation: {exc}")

try:
    response = requests.get(f"{API_URL}/results", timeout=10)
    if response.status_code == 404:
        st.info("No evaluation results are available yet.")
    else:
        response.raise_for_status()
        results = response.json()["results"]
        if results:
            latest = results[-1]
            st.metric("Overall answer faithfulness", f"{latest['faithfulness']:.3f}")
            st.metric("Overall retrieval hit-rate", f"{latest['retrieval_hit_rate']:.3f}")
            table = [
                {
                    "Run": result["run_id"],
                    "Dataset": result["dataset"],
                    "Questions": result["num_evaluated_questions"],
                    "Retrieval hit-rate": result["retrieval_hit_rate"],
                    "Answer faithfulness": result["faithfulness"],
                    "Failed evaluations": result["failed_evaluation_count"],
                }
                for result in results
            ]
            st.dataframe(table, use_container_width=True)
except requests.RequestException as exc:
    st.error(f"Could not reach RAGLens API: {exc}")
