"""Sofia resource and location checks. Keep the grant identifier out of the repository."""

import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath

from decisionlift.core.utils.locking import file_lock

GPU = "zen4_h200"
CPU = "zen5_dense"
# Sofia gives 1.9 GB per CPU core. Row planning holds a dataset, ten tokenizers and TF-IDF tables.
CPUS = {GPU: 24, CPU: 16}
PROJECT_ENV = "DECISIONSUBTEXT_SOFIA_PROJECT"
RUN_ENV = "DECISIONSUBTEXT_RUN_ID"
OUTPUT_ENV = "DECISIONSUBTEXT_OUTPUT_ROOT"
PILOT_SITE = {"cluster": "sofia", "partition": GPU, "device": "h200"}
RETURN_MANIFEST = "SOFIA-RETURN.json"


def pilot_site():
    """Require Sofia for new experiment0 pilot evidence."""
    if is_sofia():
        return PILOT_SITE.copy()
    raise RuntimeError("Pilots require Tier-1 Sofia")


def component(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Expected a single project, account, version or run identifier")
    return name


def project_path(value: str) -> PurePosixPath:
    """The proposed compute mount must be confirmed on the award before first use."""
    path = PurePosixPath(value)
    if (
        str(path) != value
        or len(path.parts) != 5
        or path.parts[:3] != ("/", "sofia", "projects")
        or path.name != "DecisionSubtext"
    ):
        raise ValueError("Expected /sofia/projects/GRANT/DecisionSubtext")
    component(path.parts[3])
    return path


def is_sofia():
    cluster = os.getenv("SLURM_CLUSTER_NAME")
    return cluster == "sofia" if cluster else PROJECT_ENV in os.environ


def run_root():
    project = project_path(os.getenv(PROJECT_ENV, ""))
    run = component(os.getenv(RUN_ENV, ""))
    root = Path(project / "runs" / run)
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError("Sofia requires a native project run directory without links")
    return root


def output_root():
    root = run_root() / "output"
    if os.getenv(OUTPUT_ENV) != str(root) or root.resolve() != root:
        raise ValueError("Sofia outputs must stay in the selected run")
    return root


def writer_lock(root, timeout=0):
    """Serialize Sofia writers and the final seal without changing the returned tree."""
    path = root.parent / ".locks" / (component(root.name) + ".lock")
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Linked Sofia writer lock")
    return file_lock(path, timeout=timeout)


def _task_locks(root):
    return root.parent / ".locks" / f"{component(root.name)}.tasks"


@contextmanager
def task_lock(root, name, *, wait=300):
    """Let array tasks write side by side, one process per task, and keep the seal out.

    A task takes its own lock while it holds the run lock for a moment. The seal holds the run
    lock throughout and needs every task lock, so neither can start during the other.
    """
    path = _task_locks(root) / (component(name) + ".lock")
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Linked Sofia task lock")
    with ExitStack() as held:
        with writer_lock(root, wait):
            held.enter_context(file_lock(path, timeout=0))
        yield


@contextmanager
def quiet(root):
    """Hold the run lock and every task lock. Fails while any writer is alive."""
    with writer_lock(root), ExitStack() as held:
        folder = _task_locks(root)
        for path in sorted(folder.glob("*.lock")) if folder.is_dir() else []:
            held.enter_context(file_lock(path, timeout=0))
        yield


def allocation(partition, env=None):
    """Check Slurm's allocation before using site storage or initializing a model."""
    env = os.environ if env is None else env
    if (
        partition not in CPUS
        or env.get("SLURM_CLUSTER_NAME") != "sofia"
        or not re.fullmatch("[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        or env.get("SLURM_JOB_PARTITION") != partition
        or env.get("SLURM_JOB_NUM_NODES") != "1"
        or env.get("SLURM_CPUS_PER_TASK") != str(CPUS[partition])
        or env.get("SLURM_NTASKS", "1") != "1"
        or not env.get("SLURM_JOB_ACCOUNT")
        or env["SLURM_JOB_ACCOUNT"] != env.get("DECISIONSUBTEXT_SOFIA_ACCOUNT")
    ):
        raise RuntimeError(
            f"Expected a single-task Sofia {partition} allocation with an explicit account"
        )
    gpus = env.get("SLURM_GPUS_ON_NODE")
    if partition == GPU and gpus != "1":
        raise RuntimeError("The Sofia H200 worker requires exactly one GPU and 24 cores")
    if partition == CPU and gpus not in (None, "0"):
        raise RuntimeError("The Sofia CPU worker may not reserve a GPU")
    return {
        "cluster": "sofia",
        "partition": partition,
        "job_id": env["SLURM_JOB_ID"],
        "cpus": CPUS[partition],
        "gpus": int(partition == GPU),
    }


def require_worker(partition):
    context = allocation(partition)
    root = output_root()
    if not root.parent.is_dir():
        raise ValueError("Missing Sofia run directory")
    if os.path.lexists(root.parent / RETURN_MANIFEST):
        raise ValueError("Run already sealed for Leuven")
    return context
