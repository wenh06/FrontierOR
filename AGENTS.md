# Repository Rules (`FrontierOR`)

## 1. Hard Red Line: `.env` and Secrets (NEVER Violate)

- **NEVER directly access `.env`** (or any `.env.*` file other than `.env.example`) under any circumstance.
  - Forbidden actions include `read_file`, `edit_file`, `write_file`, `cat`, `head`, `tail`, `grep`, `sed`, `awk`, `python -c` with `dotenv_values`, or any other tool/script that reads, inspects, checks, or modifies `.env`.
- **`.env` is maintained solely by the user.**
  - Only actual application code that needs external credentials at runtime (e.g., `frontieror` CLI, `agent.llm`) may load `.env` inside its own process.
  - Agents must **never** touch, print, log, echo, or inspect the loaded secret values (do not run `env`, `printenv`, `os.environ` dumps, or print key presence/values).
- All non-secret LLM configuration (`base_url`, `model`, `wire_api`, `reasoning_effort`, routing) belongs in `frontieror.toml`, not `.env`.

## 2. Competition & Repository Constraints

- **Never run `frontieror submit` without explicit user permission** (strict daily submission quota).
- **Do not edit `official_starter/` or `toolkit/` directly**; sync upstream changes via `git submodule update --remote official_starter && python3 sync_official.py`.
- **Keep `algorithms/` tracked in Git** so each submission maps cleanly to a commit hash.
- **No guessing on external API specs**: verify model slugs, endpoints, and request parameters against official documentation or live probes before editing.

## 3. Sandbox & Code Quality Guards

- **Solver ABI trap**: never import both `highspy` and `ortools` in the same Python process (`libhighs` symbol collision). Isolate a secondary solver in a subprocess or use `ortools.linear_solver.pywraplp`.
- **Formatting compatibility**: all tracked Python files outside `official_starter/` and `toolkit/` must pass `ruff check` and `pre-commit` (`black --line-length=128` targeting `py313`, `flake8`, `isort --profile=black`). Always keep parentheses in multi-exception handlers (`except (A, B):`).
