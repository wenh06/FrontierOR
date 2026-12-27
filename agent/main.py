"""Your agent goes here. The toolkit calls `find_algorithm` once per problem, with the problem, the toolkit's tools and
`settings`, the [agent] table of frontieror.toml.

Uses the multi-provider LLM client in `agent.llm` (configured in `frontieror.toml` with keys in `.env`) to generate,
test, and iteratively fix candidate algorithms.
"""

from agent import prompts
from agent.llm import LLMMessage, UsageTracker, build_role_client
from frontieror import Problem, Tools


def find_algorithm(problem: Problem, tools: Tools, settings: dict) -> None:
    """Writes an algorithm for the problem and saves it with `tools.save`.

    Args:
        problem: The problem to solve.
        tools: The toolkit's tools, including `log`, `log_file`, `test`, and `save`.
        settings: The [agent] table from the frontieror.toml file.

    The function should call `tools.save(code)` with the final code to save it.
    """
    tools.log(f"finding an algorithm for problem {problem.name} ({problem.slug})")
    tracker = UsageTracker()
    client = build_role_client(settings, role="coder", tracker=tracker)
    task = prompts.task(problem, tools.environment)
    messages = [LLMMessage(role="user", content=task)]
    best_code, best_passed = None, -1

    try:
        for attempt in range(1, settings.get("max_attempts", 5) + 1):
            tools.log(f"attempt #{attempt}")
            response = client.chat(messages)
            reply = response.content
            tools.log(
                f"attempt #{attempt} llm={response.provider}/{response.model} "
                f"({response.wire_api}, {response.latency_s}s, "
                f"in={response.usage.input_tokens}, out={response.usage.output_tokens}, "
                f"reason={response.usage.reasoning_tokens})"
            )
            tools.log_file(f"reply-{attempt}.md", reply)

            code = prompts.extract_code(reply)
            if code is None:
                feedback = prompts.NO_CODE_PROMPT
            else:
                report = tools.test(code)
                passed = len(report.results) - len(report.failures)
                tools.log(f"attempt {attempt}: {passed} of {len(report.results)} public instances passed")

                if passed > best_passed:
                    best_code, best_passed = code, passed
                if report.passed:
                    break

                feedback = prompts.fix(report.failures)
            # Each follow-up holds the task, the last reply and what went wrong with it.
            messages = [
                messages[0],
                LLMMessage(role="assistant", content=reply),
                LLMMessage(role="user", content=feedback),
            ]
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    tools.log(f"token usage summary: {tracker.summary()}")
    if best_code is None:
        tools.log("agent failed to find a working algorithm, so no algorithm was saved")
    else:
        tools.save(best_code)
