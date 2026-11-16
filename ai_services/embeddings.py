"""S5: embed job postings with Azure OpenAI → `embeddings.parquet`.

Reads `cleaned_postings.parquet` (`job_id`, `title`, `description_text`, `company_name`,
`department`) and writes `embeddings.parquet` (`job_id`, `embedding` list<float32> of length
`EMBED_DIM`, `embedding_source`), as in `docs/data_contract.md`.

What is embedded:
- `description`: the title, a blank line, then the description (cut to `EMBED_MAX_CHARS`).
- `title`: for postings without a description (`description_text` empty), the title, company
  name and department. Without a vector these postings never appear in hybrid search.

Incremental and resumable: a posting is skipped when it was already embedded from the same
source (in the output file or in part files of an interrupted run). S2 keeps each posting's
earliest description, so the text does not change; a posting that was embedded from its title
and later gets a description is embedded again. Each batch is saved as a part file under
`<output>.parts/`; the output file is rewritten from them at the end and only holds postings
that are in the current input.

Usage: python -m ai_services.embeddings [--input PATH] [--output PATH] [--limit N]
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openai import AzureOpenAI
from tqdm import tqdm

from ai_services.common import get_openai_client, load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

INPUT_COLUMNS = ["job_id", "title", "description_text", "company_name", "department"]
SCHEMA = pa.schema(
    [("job_id", pa.string()), ("embedding", pa.list_(pa.float32())), ("embedding_source", pa.string())]
)


def _present(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def embedding_input(row: dict, max_chars: int) -> tuple[str, str]:
    """Return (text to embed, embedding_source) for one posting."""
    if _present(row["description_text"]):
        return f"{row['title']}\n\n{row['description_text']}"[:max_chars], "description"
    parts = [row[c] for c in ("title", "company_name", "department") if _present(row[c])]
    return "\n".join(parts)[:max_chars], "title"


def read_done(output: Path, parts_dir: Path) -> pd.DataFrame:
    """Embeddings already computed: the previous output plus parts of an interrupted run."""
    frames = [pd.read_parquet(output)] if output.exists() else []
    frames += [pd.read_parquet(p) for p in sorted(parts_dir.glob("part-*.parquet"))]
    if not frames:
        return pd.DataFrame({name: pd.Series(dtype=object) for name in SCHEMA.names})
    done = pd.concat(frames, ignore_index=True)
    if "embedding_source" not in done:  # files written before embedding_source existed
        done["embedding_source"] = "description"
    done["embedding_source"] = done["embedding_source"].fillna("description")
    return done.drop_duplicates("job_id", keep="last")


def embed_batch(client: AzureOpenAI, model: str, dim: int, texts: list[str]) -> list[np.ndarray]:
    response = client.embeddings.create(model=model, input=texts, dimensions=dim)
    vectors = [np.asarray(d.embedding, dtype=np.float32) for d in sorted(response.data, key=lambda d: d.index)]
    if len(vectors) != len(texts) or any(v.shape != (dim,) for v in vectors):
        raise RuntimeError(f"Unexpected embeddings response: {len(vectors)} vectors for {len(texts)} inputs")
    return vectors


def write_table(table: pa.Table, path: Path) -> None:
    """Write an Arrow table atomically, keeping the float32 list type."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def run(input_path: Path, output: Path, limit: int | None, settings: dict) -> None:
    ai = settings["ai"]
    model, dim = ai["EMBED_MODEL"], ai["EMBED_DIM"]
    batch_size, max_chars = ai["EMBED_BATCH_SIZE"], ai["EMBED_MAX_CHARS"]
    parts_dir = output.with_name(output.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    postings = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    inputs = [embedding_input(row, max_chars) for row in postings.to_dict("records")]
    postings["text"] = [text for text, _ in inputs]
    postings["embedding_source"] = [source for _, source in inputs]

    done = read_done(output, parts_dir)
    done_source = done.set_index("job_id")["embedding_source"]
    is_done = postings["embedding_source"].eq(postings["job_id"].map(done_source))
    todo = postings[~is_done]
    if limit is not None:
        todo = todo.head(limit)
    logger.info(
        "Input: %d postings (%d from title only), already embedded: %d, to embed: %d",
        len(postings), postings["embedding_source"].eq("title").sum(), is_done.sum(), len(todo),
    )

    client = get_openai_client(settings) if len(todo) else None
    next_part = len(list(parts_dir.glob("part-*.parquet")))
    n_chars = 0
    for start in tqdm(range(0, len(todo), batch_size), unit="batch"):
        batch = todo.iloc[start:start + batch_size]
        texts = batch["text"].tolist()
        n_chars += sum(map(len, texts))
        vectors = embed_batch(client, model, dim, texts)
        part = pa.table(
            {"job_id": batch["job_id"].tolist(), "embedding": vectors,
             "embedding_source": batch["embedding_source"].tolist()},
            schema=SCHEMA,
        )
        pq.write_table(part, parts_dir / f"part-{next_part:05d}.parquet")
        next_part += 1

    # Rebuild the output from everything embedded so far, keeping only current postings.
    done = read_done(output, parts_dir)
    done = done[done["job_id"].isin(postings["job_id"])].sort_values("job_id", ignore_index=True)
    write_table(pa.Table.from_pandas(done[SCHEMA.names], schema=SCHEMA, preserve_index=False), output)
    shutil.rmtree(parts_dir)
    logger.info(
        "Wrote %d embeddings to %s (%s; %d input postings not embedded yet; ~%d chars sent this run)",
        len(done), output, done["embedding_source"].value_counts().to_dict(),
        len(postings) - len(done), n_chars,
    )


def main() -> None:
    settings = load_settings()
    exchange = settings["paths"]["exchange_dir"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=f"{exchange}/cleaned_postings.parquet")
    parser.add_argument("--output", default=f"{exchange}/embeddings.parquet")
    parser.add_argument("--limit", type=int, help="embed at most this many new postings (trial)")
    args = parser.parse_args()
    setup_logging()
    run(project_path(args.input), project_path(args.output), args.limit, settings)


if __name__ == "__main__":
    main()
