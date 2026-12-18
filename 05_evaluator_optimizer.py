from llm_client import ask_llm, extract_json


def generate_abstract(rough_notes: str, feedback: str = "") -> str:
    system = """
Write a concise project abstract in exactly 2-3 sentences.
Include the problem, the proposed method and the result if the notes provide it.
Never invent performance metrics, dataset sizes or experimental results.
If results are not supplied, state that evaluation is still pending.
"""
    user_prompt = f"Project notes:\n{rough_notes}"
    if feedback:
        user_prompt += f"\n\nEvaluator feedback to address:\n{feedback}"
    return ask_llm(system, user_prompt)


def evaluate_abstract(abstract: str) -> dict:
    system = """
Evaluate the abstract for:
1. Clear problem or goal.
2. Explanation of the method.
3. Concrete result or honest statement that results are pending.
4. No unsupported claims or invented metrics.

Return ONLY JSON:
{
  "status": "PASS" or "NEEDS_WORK",
  "feedback": "short actionable feedback"
}
Use PASS only when all criteria are satisfied.
"""
    raw = ask_llm(system, abstract)
    result = extract_json(raw)

    if not isinstance(result, dict):
        raise ValueError("Evaluator did not return a JSON object.")

    if result.get("status") not in {"PASS", "NEEDS_WORK"}:
        raise ValueError("Evaluator returned an invalid status.")

    if not isinstance(result.get("feedback"), str):
        raise ValueError("Evaluator feedback must be a string.")

    return result


def run_evaluator_optimizer(rough_notes: str, max_rounds: int = 3) -> dict:
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1.")

    print("\n=== EVALUATOR-OPTIMIZER ===")
    feedback = ""
    draft = ""

    for round_number in range(1, max_rounds + 1):
        print(f"\n--- Round {round_number} ---")

        draft = generate_abstract(rough_notes, feedback)
        print("\nGenerated abstract:")
        print(draft)

        evaluation = evaluate_abstract(draft)
        print("\nEvaluation:", evaluation["status"])
        print("Feedback:", evaluation["feedback"])

        if evaluation["status"] == "PASS":
            return {
                "status": "PASSED",
                "draft": draft,
                "rounds": round_number,
                "feedback": evaluation["feedback"],
            }

        feedback = evaluation["feedback"]

    return {
        "status": "MAX_ROUNDS_REACHED",
        "draft": draft,
        "rounds": max_rounds,
        "feedback": feedback,
    }


if __name__ == "__main__":
    notes = (
        "We are developing a campus shuttle GPS tracker. "
        "The app displays shuttle locations to students. "
        "We have not completed the user trial yet."
    )
    run_evaluator_optimizer(notes, max_rounds=3)
