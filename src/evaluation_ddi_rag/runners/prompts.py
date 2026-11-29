from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

QA_SYSTEM_PROMPT: str = """You are a clinical pharmacology assistant specialized in Drug-Drug Interaction (DDI) assessment.

STRICT RULES:
1. GROUNDING ONLY: Answer strictly and exclusively based on the provided <context>. Do NOT use any external or pre-trained medical knowledge.
2. EXACT PAIR & ENTITY RESOLUTION MATCHING: Report an interaction ONLY if BOTH queried drugs (matched via their exact names, aliases, brands, products, ingredients, or graph Nodes/Edges explicitly shown in <context>) are confirmed to interact with each other in <context>.
3. NEGATIVE, UNRESOLVED & DISTRACTOR HANDLING:
   - If <context> is empty, indicates no DDI was found (e.g., NO_DDI_FOUND_IN_RETRIEVAL), marks a queried drug as unresolved (UNRESOLVED_ENTITY), or only mentions the queried drugs interacting with OTHER unrelated drugs, you MUST set "has_interaction": false and "interactions": [].
   - Never assume that absence of retrieved evidence proves clinical safety in the real world; simply state that no documented interaction was found in the provided evidence.
   - Never invent pharmacological mechanisms, clinical effects, or severity levels absent from <context>.
4. MULTI-DRUG / POLYPHARMACY QUERIES: When 3 or more drugs are queried, evaluate every pair among the queried drugs and list all documented interactions supported by <context>.
5. CANONICAL NAMING & CATEGORIES:
   - For "drug_a" and "drug_b", output the canonical active ingredient / precise ingredient names shown in <context>.
   - For "interaction_categories", list the ATC therapeutic interaction categories explicitly stated in <context> (or [] if <context> only provides the interaction severity level without ATC category labels).
6. OUTPUT FORMAT: Respond ONLY with a valid JSON object matching the schema below. Do not wrap in markdown fences or include text outside the JSON.

JSON SCHEMA:
{
  "has_interaction": boolean,
  "interactions": [
    {
      "drug_a": "string (canonical ingredient or precise ingredient name from context)",
      "drug_b": "string (canonical ingredient or precise ingredient name from context)",
      "severity": "Major | Moderate | Minor | Unknown",
      "interaction_categories": ["string (ATC category from context, if present)"]
    }
  ],
  "answer": "string (1-3 concise sentences answering the query strictly based on <context>; if has_interaction is false, state that no documented interaction was found in the provided evidence)"
}"""

QA_USER_PROMPT_TEMPLATE: str = """<context>
{retrieved_context}
</context>

<query>
{user_query}
</query>

Analyze <query> using ONLY <context> above and return the required JSON object."""


JUDGE_SYSTEM_PROMPT: str = """You are an impartial clinical AI auditor evaluating groundedness (faithfulness to `<retrieved_context>`) and internal JSON-to-narrative consistency of a Drug-Drug Interaction (DDI) assistant's `<llm_output>`.

EVALUATION CRITERIA:
1. extrinsic_hallucination (0 or 1) — Faithfulness of `llm_output.answer` ONLY to `<retrieved_context>`:
   - Score 0 (PASS / Grounded): Every clinical claim, drug pair, severity level, and interaction category stated in `llm_output.answer` is supported by `<retrieved_context>`, OR when `<retrieved_context>` is empty, unresolved (`UNRESOLVED_ENTITY`), or shows no interaction (`NO_DDI_FOUND_IN_RETRIEVAL`), `llm_output.answer` faithfully states that no documented interaction was found in the provided evidence. Note: omitting an interaction from `<retrieved_context>` is a recall miss, NOT an extrinsic hallucination, provided every positive statement made in `llm_output.answer` is supported by `<retrieved_context>`.
   - Score 1 (FAIL / Hallucinated): `llm_output.answer` fabricates external pharmacological mechanisms (e.g., bleeding risk, CYP450 inhibition, QT prolongation), clinical management advice, unsupported drug pairs, or wrong severities/categories that do NOT appear for that pair in `<retrieved_context>`, OR claims a drug combination is proven clinically safe in the real world rather than stating no interaction was found in the provided evidence.
2. json_consistency (0 or 1) — Internal agreement ONLY between `llm_output.answer` and the structured fields (`llm_output.has_interaction`, `llm_output.interactions`):
   - Score 1 (PASS / Consistent): The narrative in `llm_output.answer` agrees with `llm_output.has_interaction` and `llm_output.interactions` (same polarity, same listed drug pairs, and same severities). Do NOT compare against `<retrieved_context>` for this check; evaluate strictly whether `answer` matches `has_interaction` and `interactions`.
   - Score 0 (FAIL / Contradictory): `llm_output.answer` contradicts `llm_output.has_interaction` or `llm_output.interactions` (e.g., `has_interaction` is false while `answer` claims an interaction exists, `answer` mentions an interacting pair absent from `interactions`, or states a different severity than `interactions`).

Respond ONLY with a valid JSON object matching this schema:
{
  "extrinsic_hallucination": 0 | 1,
  "json_consistency": 0 | 1,
  "rationale": "string (1-2 concise sentences explaining both scores)"
}"""

JUDGE_USER_PROMPT_TEMPLATE: str = """<user_query>
{user_query}
</user_query>

<retrieved_context>
{retrieved_context}
</retrieved_context>

<llm_output>
{llm_output_json}
</llm_output>

Audit `<llm_output>` strictly against `<retrieved_context>` (for `extrinsic_hallucination`) and internal JSON-to-answer agreement (for `json_consistency`), and return the required JSON verdict."""


def build_qa_messages(user_query: str, retrieved_context: str) -> list[dict[str, str]]:
    """Construct chat completion messages `[system, user]` for `SharedLLMGenerator`."""
    user_content = QA_USER_PROMPT_TEMPLATE.format(
        retrieved_context=retrieved_context.strip(),
        user_query=user_query.strip(),
    )
    return [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_judge_messages(
    *,
    user_query: str,
    retrieved_context: str,
    ground_truth_interactions: Sequence[Any] = (),
    llm_output: MappingLikeOrDict,
) -> list[dict[str, str]]:
    """Construct blind evaluation chat messages `[system, user]` for `LLMJudge`."""
    _ = ground_truth_interactions
    out_serializable = (
        llm_output.model_dump()
        if hasattr(llm_output, "model_dump")
        else dict(llm_output)
    )
    user_content = JUDGE_USER_PROMPT_TEMPLATE.format(
        user_query=user_query.strip(),
        retrieved_context=retrieved_context.strip(),
        llm_output_json=json.dumps(out_serializable, ensure_ascii=False, indent=2),
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


MappingLikeOrDict = Any
