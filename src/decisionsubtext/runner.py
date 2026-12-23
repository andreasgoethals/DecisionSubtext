"""Run independent, read-only analyses in fresh kernels and publish their reports together."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
import psutil
from decisionlift.core.utils.files import atomic_output
from decisionlift.core.utils.locking import file_lock
from nbclient import NotebookClient

from decisionsubtext import paths, sofia_site


def _worker_count(workers: int | None, count: int) -> int:
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer")
    try:
        cores = len(psutil.Process().cpu_affinity())
    except (AttributeError, psutil.Error):
        cores = os.cpu_count() or 1
    # Keep one core and some RAM for the host. Four kernels is the upper bound.
    memory_slots = (psutil.virtual_memory().available - 2 * 2**30) // 2**30
    return max(1, min(count, workers or count, cores - 1, memory_slots))


def _execute(name, folder):
    start = time.perf_counter()
    book = nbformat.read(paths.REPO_ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    if any(c.get("outputs") or c.get("execution_count") is not None for c in book.cells):
        raise ValueError(f"{name} has saved execution state")
    if os.getenv("PROJECT_RUN_DIR"):
        scratch = Path(tempfile.mkdtemp(prefix=f"kernel-{name}-"))
    else:
        scratch = folder / name
        scratch.mkdir()
    env = dict(
        os.environ,
        DECISIONSUBTEXT_REPORT_STAGE=str(folder / "reports"),
        JUPYTER_PATH=str(Path(sys.prefix) / "share/jupyter"),
        IPYTHONDIR=str(scratch / "ipython"),
        JUPYTER_CONFIG_DIR=str(scratch / "config"),
        JUPYTER_DATA_DIR=str(scratch / "data"),
        JUPYTER_RUNTIME_DIR=str(scratch / "runtime"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        ARROW_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )
    probe = nbformat.v4.new_code_cell(
        f"import sys, os\nassert os.path.samefile(sys.executable, {sys.executable!r})"
    )
    book.cells.insert(0, probe)
    try:
        client = NotebookClient(book, kernel_name="python3", timeout=180, allow_errors=False)
        asyncio.run(client.async_execute(cwd=str(paths.REPO_ROOT), env=env))
        report = folder / "reports" / name / "results/notebook" / paths.REPORT
        if (
            not report.is_file()
            or not book.cells[-1].outputs
            or any(c.execution_count is None for c in book.cells if c.cell_type == "code")
        ):
            raise RuntimeError(f"Incomplete execution of {name}")
    finally:
        book.cells.pop(0)
        nbformat.write(book, folder / f"{name}.ipynb")
    elapsed = time.perf_counter() - start
    print(f"{name} finished in {elapsed:.2f}s", flush=True)
    return elapsed


def _input_state():
    """Detect a replaced export or qualification receipt during the run."""
    root = paths.output_root()
    receipts = paths.manifests_dir("qualification")
    files = [paths.results_dir(n, f"{n}_export.zip") for n in ("experiment1", "experiment2")]
    files.extend(receipts.rglob("*.json"))
    files.extend(paths.results_dir("qualification").rglob("manifest.json"))
    state = {}
    for path in files:
        try:
            s = path.stat()
        except FileNotFoundError:
            continue
        state[str(path.relative_to(root))] = (s.st_size, s.st_mtime_ns, s.st_ino)
    return state


def _publish(folder, names):
    stage = folder / "reports"
    root = paths.output_root()
    pending = []
    for name in names:
        report = Path(name) / "results/notebook" / paths.REPORT
        if not (stage / report).is_file():
            raise ValueError(f"Missing staged report for {name}")
        figures = Path(paths.FIGURES) / name
        manifest = figures / paths.FIGURE_MANIFEST
        if (root / manifest).exists() and not (stage / manifest).exists():
            raise FileExistsError(f"Preserve the previous figures for {name} before publishing")
        if (stage / manifest).is_file():
            for item in json.loads((stage / manifest).read_bytes()):
                pdf = figures / f"{item['stem']}.pdf"
                if (
                    pdf.parent != figures
                    or hashlib.sha256((stage / pdf).read_bytes()).hexdigest() != item["sha256"]
                ):
                    raise ValueError(f"Invalid staged figure for {name}")
                pending.append(pdf)
            pending.append(manifest)
        pending.append(report)
    # Check every collision before replacing even one report. Never overwrite an edited PDF.
    changed = []
    for relative in pending:
        source, target = stage / relative, root / relative
        if target.resolve() != target or source.resolve() != source:
            raise ValueError("Refusing linked report path")
        if target.exists():
            if target.read_bytes() == source.read_bytes():
                continue
            if relative.name != paths.REPORT:
                raise FileExistsError(
                    f"Preserve the previous figure version before replacing {relative}"
                )
        changed.append(relative)
    for relative in changed:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(target) as tmp:
            tmp.write_bytes((stage / relative).read_bytes())
    if any((paths.figures_dir(n) / paths.FIGURE_MANIFEST).is_file() for n in paths.EXPERIMENTS):
        from decisionsubtext.notebook import write_captions

        write_captions()


def run_all_notebooks(*, workers: int | None = None, only: str | None = None) -> Path:
    """Execute every report once, with bounded parallelism. Return the executed notebook folder."""
    if os.getenv("VSC_DATA") or os.getenv("SLURM_JOB_ID") or sofia_site.is_sofia():
        raise RuntimeError("Reports run locally")
    work = Path(os.environ["PROJECT_WORK_DIR"])
    if (
        Path((work / ".project-root").read_text().strip()) != paths.REPO_ROOT
        or Path(sys.prefix) != work / ".venv"
    ):
        raise RuntimeError("Use the checkout's locked external environment")
    if paths.output_root() != paths.REPO_ROOT / "output" or os.getenv(
        "DECISIONSUBTEXT_REPORT_STAGE"
    ):
        raise RuntimeError("Only canonical local exports may be used for a report")
    names = paths.EXPERIMENTS if only is None else (paths.experiment(only),)
    limit = _worker_count(workers, len(names))
    with file_lock(work / "temp/notebooks.lock", timeout=0):
        folder = Path(tempfile.mkdtemp(prefix="reports-", dir=work / "temp"))
        print(f"Running {len(names)} reports with {limit} kernels in {folder}", flush=True)
        start = time.perf_counter()
        before = _input_state()
        # Each thread owns one nbclient event loop and an independent Python process.
        # Exiting the pool waits for all kernels, including in the failure case.
        with ThreadPoolExecutor(max_workers=limit) as pool:
            # Start synthesis first on smaller machines. It reads both exports.
            jobs = {n: pool.submit(_execute, n, folder) for n in reversed(names)}
            times = {n: job.result() for n, job in jobs.items()}
        if before != _input_state():
            raise RuntimeError("Evidence changed during execution. Reports remain staged.")
        _publish(folder, names)
        elapsed = time.perf_counter() - start
        (folder / "timing.json").write_text(
            json.dumps({"workers": limit, "elapsed": elapsed, "seconds": times}, indent=2),
            encoding="utf-8",
        )
        print(f"Published {len(names)} reports in {elapsed:.2f}s")
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--only", choices=paths.EXPERIMENTS)
    run_all_notebooks(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
