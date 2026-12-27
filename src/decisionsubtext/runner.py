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


def _source(path):
    if path.resolve() != path or path.stat().st_nlink != 1:
        raise ValueError("Expected an unshared notebook in this checkout")
    return path.read_bytes()


def _stdout(book):
    """The final cell is the report. Never import output from older executions."""
    cells = [c for c in book.cells if c.cell_type == "code"]
    if (
        not cells
        or cells[-1] is not book.cells[-1]
        or any(
            c.execution_count is None or any(o.output_type == "error" for o in c.outputs)
            for c in cells
        )
    ):
        raise ValueError("Incomplete notebook execution")
    text = "".join(
        o.text for o in cells[-1].outputs if o.output_type == "stream" and o.name == "stdout"
    )
    if not text.strip():
        raise ValueError("Empty final report")
    return text


def _execute(name, folder):
    start = time.perf_counter()
    path = paths.REPO_ROOT / "notebooks" / f"{name}.ipynb"
    original = _source(path)
    book = nbformat.reads(original.decode("utf-8"), as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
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
    # Verify the selected kernel before any study code, without saving a machine
    # path or a second execution counter in the report.
    first = next(c for c in book.cells if c.cell_type == "code")
    source = first.source
    first.source = (
        "import os, sys\nassert os.path.samefile(sys.executable, os.environ['DST_KERNEL'])\n"
        + source
    )
    env["DST_KERNEL"] = sys.executable
    if "DECISIONSUBTEXT_LIFT_SUMMARIES" in env:
        env["DECISIONSUBTEXT_LIFT_SUMMARIES"] = str(
            Path(env["DECISIONSUBTEXT_LIFT_SUMMARIES"]).expanduser().resolve()
        )
    client = NotebookClient(
        book, kernel_name="python3", timeout=180, allow_errors=False, record_timing=False
    )
    loop = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=loop) as runner:
        runner.run(client.async_execute(cwd=str(path.parent), env=env))
    first.source = source
    nbformat.validate(book)
    report = folder / "reports" / name / "results/notebook" / paths.REPORT
    if not report.is_file() or report.read_text(encoding="utf-8") != _stdout(book):
        raise RuntimeError(f"Printed report differs for {name}")
    rendered = (nbformat.writes(book) + "\n").encode()
    elapsed = time.perf_counter() - start
    print(f"{name} finished in {elapsed:.2f}s", flush=True)
    return elapsed, original, rendered


def _input_state():
    """Detect a replaced export or experiment0 receipt during the run."""
    receipts = paths.manifests_dir("experiment0")
    names = ("experiment0", "experiment1", "experiment2")
    files = [paths.results_dir(n, f"{n}_export.zip") for n in names]
    files.extend(receipts.rglob("*.json"))
    if os.getenv("DECISIONSUBTEXT_LIFT_SUMMARIES"):
        from decisionsubtext import lift

        source = lift.folder()
        files.extend(source / n for n in ("MANIFEST.json", *lift.FILES))
    state = {}
    for path in files:
        try:
            s = path.stat()
        except FileNotFoundError:
            continue
        state[str(path)] = (s.st_size, s.st_mtime_ns, s.st_ino)
    return state


def _summaries():
    """Only combine reports still matching the final output of their own notebook."""
    from decisionsubtext.notebook import write_captions

    lines = [
        "# All results",
        "",
        "Final notebook reports in path order. Pending exports contain no scientific results.",
        "",
    ]
    for name in sorted(paths.EXPERIMENTS):
        report = paths.report_path(name)
        lines.extend([f"## {name}", ""])
        if not report.exists():
            lines.extend(["_No report recorded._", ""])
            continue
        text = report.read_text(encoding="utf-8")
        path = paths.REPO_ROOT / "notebooks" / f"{name}.ipynb"
        if text != _stdout(nbformat.reads(_source(path).decode(), as_version=4)):
            raise ValueError(f"Saved notebook and stdout differ for {name}")
        lines.extend(["~~~text", text.removesuffix("\n"), "~~~", ""])
    root = paths.output_root()
    root.mkdir(exist_ok=True, parents=True)
    for name in (paths.ALL_RESULTS, paths.CAPTIONS):
        if (root / name).resolve() != root / name:
            raise ValueError("Linked summary path")
    write_captions()
    with atomic_output(root / paths.ALL_RESULTS) as target:
        target.write_bytes("\n".join(lines).encode())


def _publish(folder, names, books=None):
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
    for path, (original, _) in (books or {}).items():
        if _source(path) != original:
            raise RuntimeError(f"Notebook changed during execution: {path.name}")
    for relative in changed:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(target) as tmp:
            tmp.write_bytes((stage / relative).read_bytes())
    for path, (original, rendered) in (books or {}).items():
        with atomic_output(path) as tmp:
            tmp.write_bytes(rendered)
            if _source(path) != original:
                raise RuntimeError(f"Notebook changed during publication: {path.name}")
    if books is not None:
        _summaries()
    else:
        from decisionsubtext.notebook import write_captions

        write_captions()


def run_all_notebooks(
    *, workers: int | None = None, only: str | None = None, summaries_only: bool = False
) -> Path:
    """Refresh the selected notebooks in place and return their canonical directory."""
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
    if summaries_only and (only or workers is not None):
        raise ValueError("Rebuild all summaries without --only or --workers")
    notebooks = paths.REPO_ROOT / "notebooks"
    with file_lock(work / "temp/notebooks.lock", timeout=0):
        if summaries_only:
            _summaries()
            return notebooks
        base = Path(os.environ.get("PROJECT_RUN_DIR", work / "temp"))
        with tempfile.TemporaryDirectory(prefix="reports-", dir=base) as directory:
            folder = Path(directory)
            print(f"Running {len(names)} reports with {limit} kernels", flush=True)
            before = _input_state()
            with ThreadPoolExecutor(max_workers=limit) as pool:
                jobs = {n: pool.submit(_execute, n, folder) for n in reversed(names)}
                completed = {}
                for name, job in jobs.items():
                    try:
                        completed[name] = job.result()
                    except Exception as error:
                        # Keep failure diagnostics outside Git and preserve earlier attempts.
                        failure = paths.logs_dir(
                            name, "notebook", str(time.time_ns()), "_failure.txt"
                        )
                        if failure.resolve() == failure:
                            failure.parent.mkdir(parents=True, exist_ok=False)
                            failure.write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
                        raise
            if before != _input_state():
                raise RuntimeError("Evidence changed during execution. Reports unchanged.")
            books = {
                notebooks / f"{n}.ipynb": (original, rendered)
                for n, (_, original, rendered) in completed.items()
            }
            _publish(folder, names, books)
        return notebooks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--summaries-only", action="store_true")
    parser.add_argument("--only", choices=paths.EXPERIMENTS)
    run_all_notebooks(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
