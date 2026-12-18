from llm_client import ask_llm, extract_json


def create_subtasks(fest_goal: str) -> list:
    system = """
You are a project orchestrator planning a college technology fest.
Break the goal into exactly 3 clear, non-overlapping subtasks.
Return ONLY a JSON array of short strings.
Each task should be specific enough for a worker to handle independently.
"""
    raw = ask_llm(system, fest_goal)
    tasks = extract_json(raw)

    if not isinstance(tasks, list) or not all(isinstance(x, str) for x in tasks):
        raise ValueError("Orchestrator must return a JSON list of strings.")

    if not tasks:
        raise ValueError("Orchestrator returned no subtasks.")

    return tasks


def run_worker(fest_goal: str, task: str) -> str:
    system = """
You are a specialist worker helping organize a college technology fest.
Work only on the assigned subtask. Provide a practical checklist,
suggested owner/role and important dependencies. Do not claim that
venues or people have actually been booked.
"""
    user_prompt = f"Overall goal: {fest_goal}\n\nYour assigned subtask: {task}"
    return ask_llm(system, user_prompt)


def combine_results(fest_goal: str, worker_outputs: list) -> str:
    system = """
You are the lead project planner.
Combine the worker notes into one organized fest plan.
Remove duplication, preserve useful details and identify unresolved decisions.
Do not invent confirmed bookings, budgets or approvals.
"""
    user_prompt = (
        f"Overall goal:\n{fest_goal}\n\n"
        "Worker outputs:\n" +
        "\n\n".join(worker_outputs)
    )
    return ask_llm(system, user_prompt)


def run_orchestrator_workers(fest_goal: str) -> dict:
    print("\n=== ORCHESTRATOR-WORKERS ===")
    print("Goal:", fest_goal)

    # 1. Orchestrator plans.
    subtasks = create_subtasks(fest_goal)
    print("\nOrchestrator created these subtasks:")
    for number, task in enumerate(subtasks, start=1):
        print(f"{number}. {task}")

    # 2. Workers execute their assigned subtasks.
    worker_outputs = []
    for task in subtasks:
        print(f"\nWorker started: {task}")
        output = run_worker(fest_goal, task)
        worker_outputs.append(output)
        print("Worker result:")
        print(output)

    # 3. Orchestrator synthesizes the results.
    final_plan = combine_results(fest_goal, worker_outputs)
    print("\nFinal combined plan:")
    print(final_plan)

    return {"subtasks": subtasks, "worker_outputs": worker_outputs, "plan": final_plan}


if __name__ == "__main__":
    goal = "Plan a 2-day inter-college technology fest for approximately 400 students."
    run_orchestrator_workers(goal)
