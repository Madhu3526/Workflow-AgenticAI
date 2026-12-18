from llm_client import ask_llm, extract_json

BUDGET_CAP = 5000

def extract_proposal(proposal_note: str) -> dict:
    system_prompt = """
You extract information from student event proposals.
Return ONLY valid JSON with exactly these keys:
{
  "event_title": string,
  "budget": number or null,
  "headcount": number or null,
  "duration": string or null
}
Rules:
- Extract values only when they are stated or clearly implied.
- Do not invent a budget or headcount.
- The budget must be a number, without currency symbols or commas.
- If a field is missing, use null.
"""
    raw_response = ask_llm(system_prompt, proposal_note)
    data = extract_json(raw_response)

    required_keys = {"event_title", "budget", "headcount", "duration"}
    if not isinstance(data, dict) or not required_keys.issubset(data):
        raise ValueError("The LLM response did not contain the required JSON fields.")

    return data


def validate_proposal(data: dict) -> tuple[bool, str]:
    
    budget = data.get("budget")

    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        return False, "A numeric budget is required."

    if budget <= 0:
        return False, "Budget must be greater than zero."

    if budget > BUDGET_CAP:
        return False, f"Budget {budget} exceeds the allowed cap of {BUDGET_CAP}."

    headcount = data.get("headcount")
    if headcount is not None:
        if isinstance(headcount, bool) or not isinstance(headcount, int) or headcount <= 0:
            return False, "Headcount must be a positive whole number."

    if not data.get("event_title"):
        return False, "Event title is missing."

    return True, "All validation rules passed."


def format_approved_proposal(data: dict) -> str:
    system_prompt = """
You are an administrative assistant.
Turn the supplied verified event data into a concise approval summary.
Do not add facts that are not present in the data.
State clearly that this is ready for faculty review, not that it is
already officially approved. make sure it looks like a formal event proposal written to the principal.follow the format: letter format with a salutation, body and closing. Use a formal tone.
"""
    return ask_llm(system_prompt, str(data))


def run_prompt_chaining(proposal_note: str) -> dict:
    print("\n=== PROMPT CHAINING + GATE ===")
    print("Original proposal:", proposal_note)

    # STEP 1: LLM extracts fields.
    extracted_data = extract_proposal(proposal_note)
    print("\nStep 1 - Extracted data:")
    print(extracted_data)

    # GATE: Python checks deterministic rules.
    passed, reason = validate_proposal(extracted_data)
    print("\nGate:", "PASSED" if passed else "FAILED")
    print("Reason:", reason)

    # STEP 2: Do not call the formatting LLM if validation fails.
    if not passed:
        return {"status": "REJECTED", "reason": reason, "data": extracted_data}

    summary = format_approved_proposal(extracted_data)
    print("\nStep 2 - Formatted summary:")
    print(summary)

    return {"status": "READY_FOR_REVIEW", "summary": summary, "data": extracted_data}


if __name__ == "__main__":
    example = (
        "The Robotics Club requests a 2-day AI workshop for 80 students. "
        "The requested budget is 3200 rupees."
    )
    run_prompt_chaining(example)
