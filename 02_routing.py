from llm_client import ask_llm, extract_json

ROUTES = {"timetable_or_rules", "club_or_hostel", "coding_help"}


def classify_question(question: str) -> str:
    system_prompt = """
Classify the student's question into exactly one category:
- timetable_or_rules: exams, timetable, attendance, academic rules
- club_or_hostel: student clubs, events, hostel, mess, curfew
- coding_help: programming, code errors, algorithms, debugging

Return ONLY JSON in this format:
{"route": "one_category_here"}
"""
    raw = ask_llm(system_prompt, question)
    result = extract_json(raw)

    route = result.get("route") if isinstance(result, dict) else None
    if route not in ROUTES:
        raise ValueError(f"Classifier returned an invalid route: {route!r}")

    return route


def handle_timetable(question: str) -> str:
    system = """
You are a college academic helpdesk assistant.
Answer questions about exams, timetables and attendance.
Do not invent official dates or policies. If information is not supplied,
say that the student should check the official college notice.
"""
    return ask_llm(system, question)


def handle_club_hostel(question: str) -> str:
    system = """
You are a college clubs and hostel helpdesk assistant.
Answer clearly and politely. Do not invent college-specific rules.
If the policy is unknown, say so and direct the student to the office.
"""
    return ask_llm(system, question)


def handle_coding(question: str) -> str:
    system = """
You are a patient programming tutor.
Explain the likely issue step by step, then show a small corrected example
when enough information is available. Ask for code if the question lacks it.
"""
    return ask_llm(system, question)


def run_routing(question: str) -> dict:
    print("\n=== ROUTING ===")
    print("Question:", question)

    route = classify_question(question)
    print("Selected route:", route)

    handlers = {
        "timetable_or_rules": handle_timetable,
        "club_or_hostel": handle_club_hostel,
        "coding_help": handle_coding,
    }

    answer = handlers[route](question)
    print("\nSpecialist answer:")
    print(answer)

    return {"route": route, "answer": answer}


if __name__ == "__main__":
    run_routing("Why does my Java array code throw an ArrayIndexOutOfBoundsException?")
