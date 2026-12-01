"""Pipeline state in Azure Blob Storage: download it before a run, upload it after.

The daily workflow keeps everything that is expensive to rebuild in the Blob container
`azure.state_container` (docs/azure.md section 4), under the same paths as below `data/`:
`staging.duckdb`, `load_state/` (S7), `exchange/` (contract files, incl. the S5 outputs)
and `graph_state/` (graph load). The Blob copy is the master.

- `pull` downloads every state blob to `data/` (or `--dest`). Each file is written to a
  temporary name first and then renamed, so an interrupted download never leaves half a file.
- `push` uploads the local state files that differ from the blob (by MD5, stored as the
  blob's Content-MD5). Every file is checked first: a Parquet file must have readable
  metadata and the DuckDB file must open. A file that fails is not uploaded (the blob keeps
  the previous version) and the command exits with an error after uploading the others.
  `push` never deletes blobs, so a file missing locally cannot erase the master.

The workflow pushes after a successful run and also after a failed step: every stage can
resume, `load_state/` and `graph_state/` record what is already in Cosmos DB and Gremlin,
and S5 outputs are paid for, so keeping them avoids writing or paying twice.

Run (AZURE_STORAGE_CONNECTION_STRING in .env or the environment):
    python -m etl.state list                          # blobs with size, time and MD5
    python -m etl.state pull                          # Blob → data/
    python -m etl.state pull --dest /tmp/state        # Blob → another folder (local look)
    python -m etl.state push --dry-run                # what would be uploaded
    python -m etl.state push                          # data/ → Blob
    python -m etl.state push --prefix test/           # to test/<path> instead (tests only)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from etl.common import load_env, load_settings, project_path, setup_logging

logger = logging.getLogger(__name__)

CONNECTION_ENV = "AZURE_STORAGE_CONNECTION_STRING"
MAX_CONCURRENCY = 4
CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class StateSpec:
    files: tuple[str, ...]
    dirs: tuple[str, ...]
    exclude: tuple[str, ...]

    def includes(self, name: str) -> bool:
        """Whether a path relative to the data folder (or a blob name) is pipeline state."""
        if any(name.startswith(prefix) for prefix in self.exclude):
            return False
        return name in self.files or any(name.startswith(f"{d}/") for d in self.dirs)


def load_spec(settings: dict) -> StateSpec:
    azure = settings["azure"]
    return StateSpec(
        tuple(azure["state_files"]), tuple(azure["state_dirs"]), tuple(azure.get("state_exclude", []))
    )


def local_state_files(root: Path, spec: StateSpec) -> list[str]:
    """State files under `root`, as sorted relative POSIX paths (temporary files skipped)."""
    names = [f for f in spec.files if (root / f).is_file()]
    for d in spec.dirs:
        base = root / d
        if base.is_dir():
            names += [p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file()]
    return sorted(
        n for n in names
        if spec.includes(n) and not Path(n).name.startswith(".") and not n.endswith((".part", ".wal", ".tmp"))
    )


def file_md5(path: Path) -> bytes:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.digest()


def check_file(path: Path) -> str | None:
    """None when the file is usable, else the reason it is not."""
    try:
        if path.suffix == ".parquet":
            pq.read_metadata(path)
        elif path.suffix == ".duckdb":
            # A read-write open replays and checkpoints a leftover WAL, so the uploaded file
            # holds every committed transaction.
            con = duckdb.connect(str(path))
            try:
                con.execute("CHECKPOINT")
                con.execute("SELECT count(*) FROM duckdb_tables()").fetchone()
            finally:
                con.close()
        elif path.stat().st_size == 0:
            return "empty file"
    except Exception as exc:  # noqa: BLE001 - any failure means "do not upload"
        return f"{type(exc).__name__}: {exc}"
    return None


def container_client(settings: dict):
    from azure.storage.blob import BlobServiceClient

    load_env()
    conn = os.getenv(CONNECTION_ENV)
    if not conn:
        raise SystemExit(f"{CONNECTION_ENV} is not set (.env or environment)")
    service = BlobServiceClient.from_connection_string(conn)
    return service.get_container_client(settings["azure"]["state_container"])


def remote_state(container, spec: StateSpec, prefix: str) -> dict[str, object]:
    """State blobs under `prefix`, by name relative to the prefix."""
    blobs = {}
    for blob in container.list_blobs(name_starts_with=prefix or None):
        name = blob.name[len(prefix):]
        if spec.includes(name):
            blobs[name] = blob
    return blobs


def _mb(size: int) -> str:
    return f"{size / 1e6:,.1f} MB"


def run_list(settings: dict, prefix: str) -> None:
    spec = load_spec(settings)
    blobs = remote_state(container_client(settings), spec, prefix)
    for name, blob in sorted(blobs.items()):
        md5 = blob.content_settings.content_md5
        logger.info(
            "%-45s %12s  %s  md5=%s", name, _mb(blob.size), blob.last_modified.isoformat(timespec="seconds"),
            md5.hex()[:8] if md5 else "-",
        )
    logger.info("%d state blobs, %s", len(blobs), _mb(sum(b.size for b in blobs.values())))


def run_pull(settings: dict, dest: Path, prefix: str, dry_run: bool) -> None:
    spec = load_spec(settings)
    container = container_client(settings)
    blobs = remote_state(container, spec, prefix)
    if not blobs:
        raise SystemExit(f"No state blobs under {prefix or '(container root)'}")
    for name in spec.files:
        if name not in blobs:
            raise SystemExit(f"State blob {prefix}{name} is missing; refusing to run on partial state")
    total = 0
    for name, blob in sorted(blobs.items()):
        target = dest / name
        total += blob.size
        if dry_run:
            logger.info("would download %s (%s) → %s", name, _mb(blob.size), target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        with part.open("wb") as f:
            container.download_blob(blob.name, max_concurrency=MAX_CONCURRENCY).readinto(f)
        os.replace(part, target)
        logger.info("downloaded %s (%s)", name, _mb(blob.size))
    logger.info("%s %d state files, %s, to %s", "Would pull" if dry_run else "Pulled", len(blobs), _mb(total), dest)


def run_push(settings: dict, src: Path, prefix: str, dry_run: bool) -> None:
    from azure.storage.blob import ContentSettings

    spec = load_spec(settings)
    container = container_client(settings)
    blobs = remote_state(container, spec, prefix)
    names = local_state_files(src, spec)
    if not names:
        raise SystemExit(f"No local state files under {src}")

    failed: list[str] = []
    uploaded = unchanged = 0
    for name in names:
        path = src / name
        problem = check_file(path)
        if problem:
            logger.error("NOT uploading %s: %s", name, problem)
            failed.append(name)
            continue
        md5 = file_md5(path)
        blob = blobs.get(name)
        if blob is not None and blob.content_settings.content_md5 == bytearray(md5):
            unchanged += 1
            continue
        size = path.stat().st_size
        if dry_run:
            logger.info("would upload %s (%s)", name, _mb(size))
            uploaded += 1
            continue
        with path.open("rb") as f:
            container.upload_blob(
                prefix + name, f, overwrite=True, length=size, max_concurrency=MAX_CONCURRENCY,
                content_settings=ContentSettings(content_md5=bytearray(md5)),
            )
        uploaded += 1
        logger.info("uploaded %s (%s, md5 %s)", name, _mb(size), base64.b16encode(md5).decode().lower()[:8])

    missing = sorted(set(blobs) - set(names))
    for name in missing:
        logger.warning("%s is in Blob but not local; left as it is", name)
    logger.info(
        "%s %d files, %d unchanged, %d not uploaded (failed checks), %d only in Blob",
        "Would upload" if dry_run else "Uploaded", uploaded, unchanged, len(failed), len(missing),
    )
    if failed:
        raise SystemExit(f"{len(failed)} state files failed their check and were not uploaded: {', '.join(failed)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["list", "pull", "push"])
    parser.add_argument("--dest", type=Path, help="pull: target folder (default: paths.data_dir)")
    parser.add_argument("--src", type=Path, help="push: source folder (default: paths.data_dir)")
    parser.add_argument("--prefix", default="", help="blob name prefix, e.g. test/ (default: none)")
    parser.add_argument("--dry-run", action="store_true", help="show what would be transferred")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    logging.getLogger("azure").setLevel(logging.WARNING)
    args = parse_args()
    settings = load_settings()
    data_dir = project_path(settings["paths"]["data_dir"])
    if args.prefix and not args.prefix.endswith("/"):
        raise SystemExit("--prefix must end with '/'")
    if args.action == "list":
        run_list(settings, args.prefix)
    elif args.action == "pull":
        run_pull(settings, args.dest or data_dir, args.prefix, args.dry_run)
    else:
        run_push(settings, args.src or data_dir, args.prefix, args.dry_run)


if __name__ == "__main__":
    main()
