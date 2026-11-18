"""Manual review samples of the pipeline result, after S3 and after S4.

Writes CSV files for checking by hand; the blank columns at the end are filled with Y / N
(and a note where useful). The S3 and S4 samples have their own names and folders (both
git-ignored), so writing one never overwrites the marked files of the other.

S3 (`python -m etl.review s3`, settings in `clean.review`), in `data/clean/review/`:
- `sample_a_kept.csv`: postings kept in `clean_job` (duplicates left out), sampled per source
  in proportion to its size with a minimum per source. Checks the precision of the filters
  (is it a US software-engineering posting?) and the quality of the S3 text and company name.
- `sample_b_missed.csv`: postings of one snapshot that are in the US and whose title looks like
  an engineering role (`extract.review.near_miss`) but that the SWE title filter did not keep.
  Checks what the filters miss. Reads one snapshot from Hugging Face without descriptions
  (about a minute).

S4 (`python -m etl.review s4`, settings in `classify.review`), in `data/classify/review/`:
- `s4_skill_matches.csv`: one row per skill match, with the text around the first match
  (the match in [[ ]]). Part `random`: every AI-skill match in a sample of postings that have
  a description, no duplicate and at least one AI skill. Part `name_check`: a few postings for
  each word in `name_checks` that is often a company or a person (one posting per company;
  `word` names it and the snippet shows it). Columns to
  fill: `correct` (the text means this skill) and `requirement` (Y: asked of the candidate or
  used in the role; N: company introduction, customers, team bio or product text).
- `s4_role_titles.csv`: postings without a duplicate, sampled per role family in proportion
  to its size with a minimum per family. Columns to fill: `role_ok` and `seniority_ok` (for
  an empty `title_seniority`, Y means the title indeed names no level).

The same settings give the same samples.

Run:
    python -m etl.review s3              # S3 samples A and B
    python -m etl.review s3 --only a     # S3 sample A only (local, seconds)
    python -m etl.review s4              # S4 skill and role samples (local, seconds)
    python -m etl.review s4 --only roles
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from etl.classify import _flagged, load_taxonomy
from etl.common import get_connection, load_settings, project_path, setup_logging
from etl.extract import (
    TITLE_KEPT, US_STATUSES, apply_filters, compile_filters, read_snapshot, resolve_snapshot,
)

logger = logging.getLogger(__name__)

TEXT_PREVIEW_CHARS = 300
CHECK_COLUMNS_A = ["is_swe", "is_us", "text_ok", "company_ok", "note"]
CHECK_COLUMNS_B = ["should_be_swe", "note"]
CHECK_COLUMNS_SKILLS = ["correct", "requirement", "note"]
CHECK_COLUMNS_ROLES = ["role_ok", "seniority_ok", "note"]


def allocate(sizes: pd.Series, total: int, minimum: int) -> pd.Series:
    """Sample size per group: proportional to size, at least `minimum` (or the whole group)."""
    alloc = (sizes / sizes.sum() * total).round().astype(int).clip(lower=minimum)
    alloc = alloc.combine(sizes, min)
    while alloc.sum() > total:  # minimums pushed the total up: take from the largest groups
        alloc[alloc.idxmax()] -= 1
    return alloc


def sample_a(con: duckdb.DuckDBPyConnection, size: int, minimum: int, seed: int) -> pd.DataFrame:
    kept = con.execute(
        """
        SELECT job_id, source, company_name, title, array_to_string(locations, ' | ') AS locations,
               apply_url, posted_month, has_description,
               left(replace(coalesce(description_text, ''), chr(10), ' / '), ?) AS description_start
        FROM clean_job WHERE duplicate_of IS NULL ORDER BY job_id
        """,
        [TEXT_PREVIEW_CHARS],
    ).df()
    alloc = allocate(kept["source"].value_counts(), size, minimum)
    parts = [
        kept[kept["source"] == source].sample(n=int(n), random_state=seed)
        for source, n in alloc.items()
    ]
    out = pd.concat(parts).sort_values(["source", "job_id"]).reset_index(drop=True)
    logger.info("Sample A: %d postings (%s)", len(out), ", ".join(f"{s} {n}" for s, n in alloc.items()))
    return out.assign(**{c: "" for c in CHECK_COLUMNS_A})


def sample_b(settings: dict, snapshot: date, size: int, seed: int) -> pd.DataFrame:
    f = compile_filters(settings["filters"])
    near_miss = re.compile(settings["extract"]["review"]["near_miss"])
    con = get_connection()
    jobs = apply_filters(resolve_snapshot(read_snapshot(con, settings["dataset"]["path"], snapshot)), f)
    con.close()
    candidates = jobs[
        (jobs["title_status"] != TITLE_KEPT)
        & jobs["location_status"].isin(US_STATUSES)
        & jobs["title"].fillna("").map(lambda t: bool(near_miss.search(t)))
    ].sort_values("id")  # the snapshot read has no fixed row order; sort so the seed decides
    out = candidates.sample(n=min(size, len(candidates)), random_state=seed)
    logger.info("Sample B: %d of %d US near-miss postings on %s", len(out), len(candidates), snapshot)
    out = out.assign(locations=out["locations"].map(lambda v: " | ".join(v)))
    out = out.rename(columns={"id": "job_id", "source_slug": "company_slug"})[
        ["job_id", "source", "company_slug", "title", "title_status", "exclude_rule", "locations", "apply_url"]
    ].sort_values(["title_status", "title"]).reset_index(drop=True)
    return out.assign(**{c: "" for c in CHECK_COLUMNS_B})


# --- S4 samples ----------------------------------------------------------------------


def match_snippet(text: str, skill: dict, chars: int, word: str | None = None) -> str:
    """Text around the first match of a skill, or of `word` (Python re; the patterns are also
    valid there). The skill's exclude spans are removed first, as in S4."""
    cs = bool(skill.get("case_sensitive", False))
    for pattern in skill.get("exclude", []):
        text = re.sub(_flagged(pattern, cs), " ", text)
    pattern = rf"(?i)\b{re.escape(word)}\b" if word else "|".join(f"(?:{p})" for p in skill["patterns"])
    m = re.search(pattern if word else _flagged(pattern, cs), text)
    if not m:
        return "(no match found by Python re)"
    before, after = text[max(0, m.start() - chars):m.start()], text[m.end():m.end() + chars]
    return f"…{before}[[{m.group()}]]{after}…".replace("\n", " / ")


SKILL_ROWS = """
    SELECT c.job_id, c.company_name, c.title, s.skill_id, d.category_id,
           c.title || chr(10) || c.description_text AS text
    FROM job_skill s JOIN clean_job c USING (job_id) JOIN skill_dictionary d USING (skill_id)
    WHERE c.has_description AND c.duplicate_of IS NULL
"""


def skill_sample(con: duckdb.DuckDBPyConnection, skills: list[dict], cfg: dict) -> pd.DataFrame:
    seed = cfg["seed"]
    with_ai = con.execute(
        f"SELECT DISTINCT job_id FROM ({SKILL_ROWS} AND d.is_ai_skill) ORDER BY job_id"
    ).df()["job_id"]
    picked = with_ai.sample(n=min(cfg["skill_postings"], len(with_ai)), random_state=seed)
    con.register("picked_df", picked.to_frame())
    random_part = con.execute(
        f"SELECT * FROM ({SKILL_ROWS} AND d.is_ai_skill) WHERE job_id IN (SELECT job_id FROM picked_df)"
    ).df().assign(part="random")
    con.unregister("picked_df")
    checks = []
    for word, skill_id in cfg["name_checks"].items():
        rows = con.execute(
            f"SELECT * FROM ({SKILL_ROWS} AND s.skill_id = ?) WHERE regexp_matches(text, ?) ORDER BY job_id",
            [skill_id, rf"(?i)\b{re.escape(word)}\b"],
        ).df()
        rows = rows[~rows["job_id"].isin(picked)]
        rows = rows.sample(frac=1, random_state=seed).drop_duplicates("company_name")
        checks.append(rows.head(cfg["name_check_per_skill"]).assign(part="name_check", word=word))
    out = pd.concat([random_part, *checks]).sort_values(["part", "job_id", "skill_id"], ascending=[False, True, True])
    out["word"] = out["word"].fillna("")
    by_id = {s["id"]: s for s in skills}
    out["snippet"] = [
        match_snippet(text, by_id[skill_id], cfg["snippet_chars"], word or None)
        for text, skill_id, word in zip(out["text"], out["skill_id"], out["word"])
    ]
    logger.info(
        "S4 skills: %d AI-skill matches in %d postings, %d name-check matches",
        len(random_part), random_part["job_id"].nunique(), len(out) - len(random_part),
    )
    out = out[["part", "job_id", "company_name", "title", "skill_id", "category_id", "word", "snippet"]]
    return out.reset_index(drop=True).assign(**{c: "" for c in CHECK_COLUMNS_SKILLS})


def role_sample(con: duckdb.DuckDBPyConnection, cfg: dict) -> pd.DataFrame:
    jobs = con.execute(
        """
        SELECT c.job_id, c.company_name, c.title, c.department, k.role_family, k.title_seniority,
               c.has_description,
               left(replace(coalesce(c.description_text, ''), chr(10), ' / '), ?) AS description_start
        FROM clean_job c JOIN classify_job k USING (job_id)
        WHERE c.duplicate_of IS NULL ORDER BY c.job_id
        """,
        [TEXT_PREVIEW_CHARS],
    ).df()
    alloc = allocate(jobs["role_family"].value_counts(), cfg["role_sample_size"], cfg["min_per_family"])
    parts = [
        jobs[jobs["role_family"] == family].sample(n=int(n), random_state=cfg["seed"])
        for family, n in alloc.items()
    ]
    out = pd.concat(parts).sort_values(["role_family", "title"]).reset_index(drop=True)
    logger.info("S4 roles: %d postings (%s)", len(out), ", ".join(f"{f} {n}" for f, n in alloc.items()))
    return out.assign(**{c: "" for c in CHECK_COLUMNS_ROLES})


# --- CLI ------------------------------------------------------------------------------


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig: opens cleanly in Excel
    logger.info("Wrote %s (%d rows)", path, len(frame))


def run_s3(settings: dict, only: str | None) -> None:
    cfg = settings["clean"]["review"]
    out_dir = project_path(settings["paths"]["data_dir"]) / "clean" / "review"
    if only in (None, "a"):
        con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
        write_csv(sample_a(con, cfg["sample_size"], cfg["min_per_source"], cfg["seed"]), out_dir / "sample_a_kept.csv")
        con.close()
    if only in (None, "b"):
        frame = sample_b(settings, cfg["missed_date"], cfg["missed_sample_size"], cfg["seed"])
        write_csv(frame, out_dir / "sample_b_missed.csv")


def run_s4(settings: dict, only: str | None) -> None:
    cfg = settings["classify"]["review"]
    out_dir = project_path(settings["paths"]["data_dir"]) / "classify" / "review"
    con = duckdb.connect(str(project_path(settings["paths"]["staging_db"])), read_only=True)
    try:
        if only in (None, "skills"):
            skills = load_taxonomy(project_path(settings["paths"]["skill_taxonomy"]))["skills"]
            write_csv(skill_sample(con, skills, cfg), out_dir / "s4_skill_matches.csv")
        if only in (None, "roles"):
            write_csv(role_sample(con, cfg), out_dir / "s4_role_titles.csv")
    finally:
        con.close()


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("s3", help="S3 samples A (kept) and B (possibly missed)").add_argument(
        "--only", choices=["a", "b"], help="write one sample only"
    )
    stages.add_parser("s4", help="S4 skill-match and role samples").add_argument(
        "--only", choices=["skills", "roles"], help="write one sample only"
    )
    args = parser.parse_args()
    settings = load_settings()
    if args.stage == "s3":
        run_s3(settings, args.only)
    else:
        run_s4(settings, args.only)


if __name__ == "__main__":
    main()
