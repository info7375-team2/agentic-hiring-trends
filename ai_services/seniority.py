"""S5: LLM seniority for postings whose title gives no level → `llm_seniority.parquet`.

Reads `needs_llm_seniority.parquet` (`job_id`, `title`, `description_text`) and writes
`llm_seniority.parquet` (`job_id`, `seniority`: Entry / Mid / Senior / Staff+ / Unknown,
`min_years_experience`: float, nullable), as in `docs/data_contract.md`.

For each posting, the chat model (`ai.CHAT_MODEL`) reads the title and description and returns
the minimum years of experience required and the level the posting states, if any. The final
level comes from the years (`ai.SENIORITY_YEARS`, P2 section 7.2); when no years are stated, the
stated level is used; otherwise the posting is Unknown.

Resumable: results are saved in part files under `<output>.parts/`; postings already in the
output or a part file are skipped. A posting whose call fails (after the client's retries) is
left out and tried again on the next run. A posting the content filter rejects is Unknown.

Usage: python -m ai_services.seniority [--input PATH] [--output PATH] [--limit N]
  --limit N   label a random sample of N postings not done yet (pilot), e.g. with
              --output data/pilot/llm_seniority.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openai
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ai_services.common import get_openai_client, load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

INPUT_COLUMNS = ["job_id", "title", "description_text"]
SCHEMA = pa.schema([("job_id", pa.string()), ("seniority", pa.string()), ("min_years_experience", pa.float64())])
OUTPUT_COLUMNS = SCHEMA.names
LEVELS = ("Entry", "Mid", "Senior", "Staff+")
UNKNOWN = "Unknown"
MAX_YEARS = 40  # anything larger is a misread, e.g. "50 years in business"

SYSTEM_PROMPT = """\
You read one US software-engineering job posting. Its title states no level. Return JSON:
{"min_years_experience": number or null, "level": "Entry" | "Mid" | "Senior" | "Staff+" | null}

min_years_experience: the minimum years of professional experience the posting asks of the
candidate.
- A range ("3-5 years") or "3+ years": the lower bound, 3.
- Years that depend on the degree ("BS and 5 years, or MS and 3 years"): the years for a
  bachelor's degree, 5 (or for the lowest degree listed).
- Several skills with their own years: the largest requirement for the role overall, not a
  single tool.
- Use "preferred" years only when no required years are given.
- Ignore years that are not the candidate's experience (company age, equity vesting, clients'
  years, tenure of the team).
- null when the posting states no number of years.

level: a level the posting explicitly names for this role, or null.
- Entry: new grad, entry-level, junior, early career. Mid: mid-level, intermediate.
- Senior: senior, lead. Staff+: staff, principal, distinguished.
- Not levels: "Member of Technical Staff", "founding engineer", company level codes (IC4, L5,
  E5), and words used for other people ("work with senior engineers") or other things
  ("entry point", "higher level").
- Do not infer a level from responsibilities, salary or years. When unsure, null.
"""


@dataclass
class Result:
    job_id: str
    seniority: str
    min_years_experience: float | None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def parse_answer(content: str | None) -> tuple[float | None, str | None]:
    """Return (min_years_experience, stated level) from the model's JSON; invalid parts become None."""
    try:
        data = json.loads(content or "")
    except json.JSONDecodeError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    years = data.get("min_years_experience")
    if isinstance(years, str):
        try:
            years = float(years.strip().rstrip("+"))
        except ValueError:
            years = None
    if isinstance(years, bool) or not isinstance(years, (int, float)) or not 0 <= years <= MAX_YEARS:
        years = None
    level = data.get("level")
    return (float(years) if years is not None else None), (level if level in LEVELS else None)


def seniority_from(years: float | None, level: str | None, thresholds: dict[str, float]) -> str:
    """Years decide the level (P2 section 7.2); a stated level is the fallback; otherwise Unknown."""
    if years is not None:
        if years >= thresholds["Staff+"]:
            return "Staff+"
        if years >= thresholds["Senior"]:
            return "Senior"
        if years >= thresholds["Mid"]:
            return "Mid"
        return "Entry"
    return level or UNKNOWN


def classify(client: Any, row: dict, ai: dict) -> Result:
    """One chat call for one posting."""
    text = f"Title: {row['title']}\n\n{row['description_text']}"[: ai["SENIORITY_MAX_CHARS"]]
    try:
        response = client.chat.completions.create(
            model=ai["CHAT_MODEL"],
            reasoning_effort=ai["SENIORITY_REASONING_EFFORT"],
            max_completion_tokens=ai["SENIORITY_MAX_COMPLETION_TOKENS"],
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        )
    except openai.BadRequestError as exc:
        if getattr(exc, "code", None) == "content_filter":
            logger.warning("Content filter rejected %s; marked Unknown", row["job_id"])
            return Result(row["job_id"], UNKNOWN, None)
        raise
    years, level = parse_answer(response.choices[0].message.content)
    usage = response.usage
    return Result(
        row["job_id"], seniority_from(years, level, ai["SENIORITY_YEARS"]), years,
        usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0,
    )


def read_done(output: Path, parts_dir: Path) -> pd.DataFrame:
    """Results already computed: the previous output plus parts of an interrupted run."""
    frames = [pd.read_parquet(output)] if output.exists() else []
    frames += [pd.read_parquet(p) for p in sorted(parts_dir.glob("part-*.parquet"))]
    if not frames:
        return pd.DataFrame({"job_id": pd.Series(dtype=str), "seniority": pd.Series(dtype=str),
                             "min_years_experience": pd.Series(dtype=float)})
    return pd.concat(frames, ignore_index=True).drop_duplicates("job_id", keep="last")


def _to_frame(results: list[Result]) -> pd.DataFrame:
    frame = pd.DataFrame([(r.job_id, r.seniority, r.min_years_experience) for r in results],
                         columns=OUTPUT_COLUMNS)
    frame["min_years_experience"] = frame["min_years_experience"].astype(float)
    return frame


def write_output(frame: pd.DataFrame, path: Path) -> None:
    """Write results atomically with the contract types (plain `string`, as in embeddings.parquet)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(frame[OUTPUT_COLUMNS], schema=SCHEMA, preserve_index=False), tmp)
    tmp.replace(path)


def run(input_path: Path, output: Path, limit: int | None, settings: dict, client: Any = None) -> pd.DataFrame:
    ai = settings["ai"]
    parts_dir = output.with_name(output.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    postings = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    done = read_done(output, parts_dir)
    todo = postings[~postings["job_id"].isin(done["job_id"])]
    if limit is not None and limit < len(todo):
        todo = todo.sample(limit, random_state=ai["SENIORITY_SAMPLE_SEED"])
    logger.info("Input: %d postings, already labelled: %d, to label: %d",
                len(postings), postings["job_id"].isin(done["job_id"]).sum(), len(todo))

    if len(todo):
        client = client or get_openai_client(settings)
    next_part = len(list(parts_dir.glob("part-*.parquet")))
    pending: list[Result] = []
    tokens = {"prompt": 0, "completion": 0}
    failed = 0

    def flush() -> None:
        nonlocal next_part
        if pending:
            write_output(_to_frame(pending), parts_dir / f"part-{next_part:05d}.parquet")
            next_part += 1
            pending.clear()

    with ThreadPoolExecutor(max_workers=ai["SENIORITY_WORKERS"]) as pool:
        futures = {pool.submit(classify, client, row, ai): row["job_id"] for row in todo.to_dict("records")}
        try:
            for future in tqdm(as_completed(futures), total=len(futures), unit="posting"):
                try:
                    result = future.result()
                except openai.OpenAIError as exc:
                    failed += 1
                    logger.warning("Call failed for %s (retried on the next run): %s", futures[future], exc)
                    continue
                tokens["prompt"] += result.prompt_tokens
                tokens["completion"] += result.completion_tokens
                pending.append(result)
                if len(pending) >= ai["SENIORITY_PART_SIZE"]:
                    flush()
        finally:
            for future in futures:  # on Ctrl-C, keep what finished and drop calls not started
                future.cancel()
            flush()

    done = read_done(output, parts_dir)
    done = done[done["job_id"].isin(postings["job_id"])].sort_values("job_id", ignore_index=True)
    write_output(done, output)
    shutil.rmtree(parts_dir)
    logger.info(
        "Wrote %d labels to %s (%s; %d with years; %d input postings not labelled yet, %d failed "
        "this run; tokens this run: %d prompt, %d completion)",
        len(done), output, done["seniority"].value_counts().to_dict(),
        done["min_years_experience"].notna().sum(), len(postings) - len(done), failed,
        tokens["prompt"], tokens["completion"],
    )
    return done


def main() -> None:
    settings = load_settings()
    exchange = settings["paths"]["exchange_dir"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=f"{exchange}/needs_llm_seniority.parquet")
    parser.add_argument("--output", default=f"{exchange}/llm_seniority.parquet")
    parser.add_argument("--limit", type=int, help="label a random sample of at most N new postings (pilot)")
    args = parser.parse_args()
    setup_logging()
    run(project_path(args.input), project_path(args.output), args.limit, settings)


if __name__ == "__main__":
    main()
