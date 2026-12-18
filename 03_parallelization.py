from concurrent.futures import ThreadPoolExecutor
from llm_client import ask_llm


def draft_announcement(raw_info: str) -> str:
    system = """
Write a lively but clear campus announcement in 1-2 short sentences.
Use only the event information supplied. Do not invent a time, venue,
registration URL or contact person.
"""
    return ask_llm(system, raw_info)


def check_missing_details(raw_info: str) -> str:
    system = """
Review the event information for missing or unclear details.
Check event date, exact start time, venue, registration method,
eligibility and contact details. Mention only details that are absent
or unclear. Do not rewrite the announcement.
"""
    return ask_llm(system, raw_info)


def run_parallelization(raw_info: str) -> dict:
    print("\n=== PARALLELIZATION ===")
    print("Input:", raw_info)

    with ThreadPoolExecutor(max_workers=2) as executor:
        announcement_future = executor.submit(draft_announcement, raw_info)
        clarity_future = executor.submit(check_missing_details, raw_info)
        announcement = announcement_future.result()
        clarity_note = clarity_future.result()

    print("\nTask A - Announcement:")
    print(announcement)
    print("\nTask B - Missing details:")
    print(clarity_note)

    return {
        "announcement": announcement,
        "clarity_note": clarity_note,
    }


if __name__ == "__main__":
    event_info = (
        "HackCampus coding event is planned for next Friday "
        "at the Main Auditorium. Students can participate in teams."
    )
    run_parallelization(event_info)
