"""Runs the full synthetic 3-stage Compound AI pipeline once, on one
HotpotQA question: LLM answer -> retriever -> world-driven tool call,
each stage digested and anchored on Sepolia at its dispatch boundary.

This is the pipeline itself, not an evaluation run; the eval harness
(Week 3-4, not built yet) calls these stages repeatedly with controlled
variation to produce the actual figures/tables in Section 6.
"""

import json
import sys

import digest
import stage_llm
import stage_retriever
import stage_tool
from anchor import anchor, _next_local_seq
from config import DEPLOYER_ADDRESS


def commit_and_anchor(stage_name: str, input_value, output_value, context_value) -> dict:
    input_digest = digest.digest(input_value)
    output_digest = digest.digest(output_value)
    context_digest = digest.digest(context_value)

    local_seq = _next_local_seq()
    commitment_id = digest.commitment_id(DEPLOYER_ADDRESS, local_seq)

    receipt = anchor(commitment_id, input_digest, output_digest, context_digest, local_seq)

    return {
        "stage": stage_name,
        "commitment_id": commitment_id,
        "local_seq": local_seq,
        "tx_hash": receipt.get("transactionHash"),
        "status": receipt.get("status"),
    }


def run_one(question_record: dict) -> dict:
    trace = []

    # Stage 1: LLM answers the question directly (no retrieved context yet,
    # matching this pipeline's ordering: answer first, then retrieve
    # supporting evidence, then a world-driven tool call unrelated to the
    # question's content, exercising three independent nondeterminism
    # sources rather than a strict RAG chain).
    llm_prompt = question_record["question"]
    llm_result = stage_llm.call(llm_prompt)
    trace.append(commit_and_anchor("llm", llm_prompt, llm_result["output"], llm_result["context"]))

    # Stage 2: retriever over the question's 10 candidate paragraphs.
    retr_input = {"question": question_record["question"], "paragraph_titles": [p["title"] for p in question_record["paragraphs"]]}
    retr_result = stage_retriever.retrieve(question_record["question"], question_record["paragraphs"], top_k=2, jitter_std=0.0)
    trace.append(commit_and_anchor("retriever", retr_input, retr_result["output"], retr_result["context"]))

    # Stage 3: world-driven tool call, independent of question content.
    tool_result = stage_tool.call()
    trace.append(commit_and_anchor("tool", {"min": 1, "max": 1_000_000}, tool_result["output"], tool_result["context"]))

    return {
        "question_id": question_record["id"],
        "llm_output": llm_result["output"],
        "retriever_output": retr_result["output"],
        "tool_output": tool_result["output"],
        "anchors": trace,
    }


if __name__ == "__main__":
    with open("data/questions_subset.json") as f:
        questions = json.load(f)

    q = questions[0]
    print(f"Running pipeline on question: {q['question']}")
    result = run_one(q)
    print(json.dumps(result, indent=2))
