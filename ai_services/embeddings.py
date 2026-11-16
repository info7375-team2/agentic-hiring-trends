"""S5: embed job postings with Azure OpenAI → `embeddings.parquet`.

Reads `cleaned_postings.parquet` (`job_id`, `title`, `description_text`) and writes
`embeddings.parquet` (`job_id`, `embedding` list<float32> of length `EMBED_DIM`), as in
`docs/data_contract.md`. The embedded text is the title followed by the description.

Incremental and resumable: postings already embedded (in the output file or in part files
of an interrupted run) are skipped, because a posting's description never changes once S2
has stored it (the earliest description is kept). Each batch is saved as a part file under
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


def embedding_schema(dim: int) -> pa.Schema:
    """Contract schema; the vector length is checked when each batch is embedded."""
    return pa.schema([("job_id", pa.string()), ("embedding", pa.list_(pa.float32()))])


def embedding_text(title: str, description: str, max_chars: int) -> str:
    """Text sent to the model: title, blank line, description, cut to `max_chars`."""
    return f"{title}\n\n{description}"[:max_chars]


def read_done(output: Path, parts_dir: Path) -> pd.DataFrame:
    """Embeddings already computed: the previous output plus parts of an interrupted run."""
    frames = [pd.read_parquet(output)] if output.exists() else []
    frames += [pd.read_parquet(p) for p in sorted(parts_dir.glob("part-*.parquet"))]
    if not frames:
        return pd.DataFrame({"job_id": pd.Series(dtype="string"), "embedding": pd.Series(dtype=object)})
    return pd.concat(frames, ignore_index=True).drop_duplicates("job_id", keep="last")


def embed_batch(client: AzureOpenAI, model: str, dim: int, texts: list[str]) -> list[np.ndarray]:
    response = client.embeddings.create(model=model, input=texts, dimensions=dim)
    vectors = [np.asarray(d.embedding, dtype=np.float32) for d in sorted(response.data, key=lambda d: d.index)]
    if len(vectors) != len(texts) or any(v.shape != (dim,) for v in vectors):
        raise RuntimeError(f"Unexpected embeddings response: {len(vectors)} vectors for {len(texts)} inputs")
    return vectors


def run(input_path: Path, output: Path, limit: int | None, settings: dict) -> None:
    ai = settings["ai"]
    model, dim = ai["EMBED_MODEL"], ai["EMBED_DIM"]
    batch_size, max_chars = ai["EMBED_BATCH_SIZE"], ai["EMBED_MAX_CHARS"]
    schema = embedding_schema(dim)
    parts_dir = output.with_name(output.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    postings = pd.read_parquet(input_path, columns=["job_id", "title", "description_text"])
    done = read_done(output, parts_dir)
    todo = postings[~postings["job_id"].isin(done["job_id"])]
    if limit is not None:
        todo = todo.head(limit)
    logger.info("Input: %d postings, already embedded: %d, to embed: %d",
                len(postings), postings["job_id"].isin(done["job_id"]).sum(), len(todo))

    client = get_openai_client(settings) if len(todo) else None
    next_part = len(list(parts_dir.glob("part-*.parquet")))
    n_chars = 0
    for start in tqdm(range(0, len(todo), batch_size), unit="batch"):
        batch = todo.iloc[start:start + batch_size]
        texts = [embedding_text(t, d, max_chars) for t, d in zip(batch["title"], batch["description_text"])]
        n_chars += sum(map(len, texts))
        vectors = embed_batch(client, model, dim, texts)
        part = pa.table({"job_id": batch["job_id"].tolist(), "embedding": vectors}, schema=schema)
        pq.write_table(part, parts_dir / f"part-{next_part:05d}.parquet")
        next_part += 1

    # Rebuild the output from everything embedded so far, keeping only current postings.
    done = read_done(output, parts_dir)
    done = done[done["job_id"].isin(postings["job_id"])].sort_values("job_id", ignore_index=True)
    table = pa.Table.from_pandas(done, schema=schema, preserve_index=False)
    _write_table(table, output)
    shutil.rmtree(parts_dir)
    missing = len(postings) - len(done)
    logger.info("Wrote %d embeddings to %s (%d input postings not embedded yet; ~%d chars sent this run)",
                len(done), output, missing, n_chars)


def _write_table(table: pa.Table, path: Path) -> None:
    """Write an Arrow table atomically, keeping the float32 list type."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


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
