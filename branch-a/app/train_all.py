"""Train every company, resumably, in one long-running job.

The scale this exists for: ~519 companies x up to 6 timeframes is a few thousand
models and days of wall time. A job that long WILL be interrupted -- a reboot, a
Docker Desktop update, a power cut, a closed laptop lid. So the design question
is not "how do we avoid stopping" but "what happens when we do".

The answer here is that stopping is free and restarting is cheap. Re-running
this module after any interruption picks up where it left off, and the mechanism
is not a saved cursor -- it is a fresh check of what is actually on disk. A saved
position can disagree with reality after a crash mid-write; the disk cannot
disagree with itself. So each restart re-reads every progress file and asks
"is this model finished?" rather than "where did I say I was?".

Three levels of resume, all pre-existing and simply used here:

  * WITHIN a model, phase1_training writes a checkpoint every epoch and restarts
    at initial_epoch=completed. Stopping at epoch 20 of 50 resumes at 21.
  * ACROSS models, a finished model's progress file says "complete" and its
    training exits in under a second. Finished work is skipped, not redone.
  * WITHIN a dataset build, the builder's build-state.json records completed
    chunks and skips them.

EACH MODEL RUNS IN A SEPARATE PROCESS. This is the one non-obvious decision and
it matters at this scale. TensorFlow does not reliably return GPU memory to the
system when a model is discarded, so training many models in one process creeps
towards out-of-memory -- typically hundreds of models in, after two days, which
is the most expensive possible time to discover it. A subprocess per model has a
few seconds of startup cost and makes the failure impossible: the OS reclaims
everything when the process exits.

THE PER-COMPANY CYCLE

With --models-remote, each company is taken from MySQL to a model on Drive in
one pass and leaves nothing behind:

    build TFRecords -> train every timeframe -> upload models -> delete TFRecords

The order is not arbitrary. Models are the only artefact that is not
rebuildable in minutes, so they leave the machine before anything is deleted,
and the delete is gated on the upload being VERIFIED rather than merely
attempted. A failed transfer therefore costs a retry; it cannot cost the work.

That gating is what makes the disk arithmetic work. A company across six
timeframes is roughly 10-17 GB, and 519 of them is several TB -- more than the
machine has. Holding one company at a time turns a storage problem into a
throughput one.

Usage:
    python -m app.train_all --experiment full --timeframes 15m --epochs 20
    python -m app.train_all --experiment full --tables AXISBANK,RELIANCE
    python -m app.train_all --experiment full --start-from 240
    python -m app.train_all --experiment full --status

    # build, train, upload to Drive, delete -- one company at a time
    python -m app.train_all --experiment full \\
        --models-remote gdrive:branch-a/models
"""

from __future__ import annotations

import argparse
import json
import os
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .artifacts import artifacts_root, ensure_directory
from .env_config import apply_env_file

DEFAULT_TIMEFRAMES = "3m,5m,15m,45m,1h,1d"
COMPLETION_SCHEMA = "branch-a-model-completion-v1"

# Set by the signal handler. Checked between models rather than acted on
# immediately: killing a training subprocess mid-epoch would discard that
# epoch's work, and the whole point here is that stopping is cheap. One extra
# model finishing after Ctrl-C costs minutes; a corrupt checkpoint costs hours.
_stopping = False


def _request_stop(signum, frame) -> None:  # noqa: ARG001
    global _stopping
    if _stopping:
        print("\nsecond interrupt - exiting immediately", flush=True)
        raise SystemExit(130)
    _stopping = True
    print("\ninterrupt received - will stop after the current model finishes.",
          "\nPress Ctrl-C again to stop right now (loses the current epoch).",
          flush=True)


class Log:
    """Writes to stdout and to a file, so a detached run is still readable.

    Line-buffered and flushed on every write. A crashed run whose last few log
    lines were still sitting in a buffer tells you nothing about why it crashed,
    and that is precisely when the log matters.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a", encoding="utf-8", buffering=1)
        # The uploader runs on its own thread and logs while the main thread is
        # logging too. Without this, two messages interleave mid-line and the log
        # becomes unreadable at exactly the moment you need it.
        self.lock = threading.Lock()

    def __call__(self, message: str = "") -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}" if message else ""
        with self.lock:
            print(line, flush=True)
            self.handle.write(line + "\n")
            self.handle.flush()


def load_companies(tables: str | None, download: str = "") -> list[dict]:
    """Companies to train, each as {id, symbol, table}.

    Three sources, in order of specificity:

    * --tables, used verbatim.
    * the download remote, when training from datasets built elsewhere. This is
      what lets the training machine work without a copy of the database at all
      -- company metadata is baked into the TFRecords at build time, so MySQL is
      needed only to answer "which companies exist", and the remote already
      knows. Saves shipping 19.6 GB to a machine that would never query it.
    * MySQL, joined against information_schema so only companies that ACTUALLY
      HAVE a price table are returned. Deriving the list from the company table
      alone would queue hundreds of symbols with no data, each failing several
      minutes in -- a log full of noise hiding the real failures.
    """
    if tables:
        names = [name.strip() for name in tables.split(",") if name.strip()]
        return [{"id": index + 1, "symbol": name.upper(), "table": name}
                for index, name in enumerate(names)]

    if download and not os.environ.get("BRANCH_A_MYSQL_HOST"):
        available = sorted(remote_listing(download))
        return [{"id": index + 1, "symbol": name, "table": name}
                for index, name in enumerate(available)]

    import mysql.connector

    connection = mysql.connector.connect(
        host=os.environ["BRANCH_A_MYSQL_HOST"],
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=os.environ["BRANCH_A_MYSQL_DATABASE"],
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=15,
    )
    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT c.company_id, c.symbol, t.table_name
            FROM company AS c
            INNER JOIN information_schema.tables AS t
                ON t.table_schema = DATABASE()
               AND (UPPER(t.table_name) = UPPER(c.symbol)
                 OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
               AND t.table_type = 'BASE TABLE'
            WHERE c.symbol IS NOT NULL AND c.symbol <> ''
            ORDER BY c.company_id
        """)
        return [{"id": int(row[0]), "symbol": str(row[1]).strip(), "table": str(row[2]).strip()}
                for row in cursor.fetchall()]
    finally:
        connection.close()


def safe_name(symbol: str) -> str:
    """Filesystem-safe symbol. M&M and names with spaces would otherwise break
    paths on Windows, where the artifacts folder usually lives."""
    return "".join(character if character.isalnum() else "_" for character in symbol.upper())


def is_complete(model_path: Path, epochs: int,
                remote_files: set[str] | None = None) -> bool:
    """True when there is nothing left to do for this model.

    Two ways that can be true.

    TRAINED. Both a progress file saying "complete" and the .keras beside it. A
    progress file alone means the run died between the two writes, and treating
    that as done would leave a permanent hole nothing ever revisits. The epoch
    comparison matters too: raising --epochs from 20 to 50 should continue those
    models, not declare them finished.

    DELIBERATELY NOT TRAINED. The trainer refuses (symbol, timeframe) pairs with
    too little data to constrain the model, and writes
    "skipped-insufficient-data" with NO .keras file. That is a settled decision,
    not an interruption, so it must count as done -- otherwise every resume
    would re-scan the same hopeless shards forever, and `reclaim` would keep the
    dataset on disk waiting for a model that is never coming.
    """
    progress = model_path.with_name(model_path.stem + ".progress.json")
    if not progress.exists():
        return False
    try:
        state = json.loads(progress.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if state.get("status") == "skipped-insufficient-data":
        return True
    model_exists = model_path.exists() or (remote_files is not None and model_path.name in remote_files)
    if not model_exists:
        return False
    return state.get("status") == "complete" and int(state.get("completed_epochs", 0)) >= epochs


def outcome(model_path: Path) -> str:
    """One-line verdict for the log, read back from what the trainer wrote.

    Deliberately reads the progress file rather than trusting the exit code. A
    zero exit means "the trainer did what it decided to do", which includes
    deciding not to train.
    """
    progress = model_path.with_name(model_path.stem + ".progress.json")
    try:
        state = json.loads(progress.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "done"
    if state.get("status") == "skipped-insufficient-data":
        return f"SKIPPED - {state.get('reason', 'insufficient data')}"
    if state.get("degenerate"):
        reasons = state.get("degenerate_reasons") or ["no signal"]
        return f"done but UNUSABLE - {reasons[0]}"
    return "done"


# Google Drive refuses further uploads once an account has pushed 750 GB in a
# rolling 24 hours. rclone surfaces that as a 403 whose message varies with the
# API version, so several spellings are matched rather than one.
#
# It is critical to tell this apart from an ordinary failure. A quota refusal
# means "come back tomorrow" and the right response is to stop the whole run
# cleanly. A network blip means "retry". Treating a quota as a normal error
# would march through the remaining 400 companies, fail every upload, and delete
# nothing -- filling the disk and losing a day.
QUOTA_MARKERS = (
    "userratelimitexceeded",
    "ratelimitexceeded",
    "quotaexceeded",
    "user rate limit exceeded",
    "storage quota",
    "limit exceeded",
)


def is_quota_error(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in QUOTA_MARKERS)


def remote_companies(remote: str, log: Log) -> set[str]:
    """Company folders already on the remote.

    This is what makes resume work when local data is deleted after upload. The
    obvious approach -- a local file recording what has been sent -- breaks in
    exactly the case it is needed for: the machine that crashed mid-upload has a
    local record that disagrees with what actually arrived. Asking the remote is
    slower by one network call at startup and cannot be wrong.
    """
    result = subprocess.run(["rclone", "lsf", remote, "--dirs-only"],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        # An empty or missing destination is normal on the first run.
        log(f"    (remote listing empty or unavailable: {result.stderr.strip()[:120]})")
        return set()
    return {line.strip().rstrip("/").upper()
            for line in result.stdout.splitlines() if line.strip()}


def upload(source: Path, destination: str, label: str, log: Log) -> tuple[bool, bool]:
    """Send one folder to the remote. Returns (ok, quota_hit).

    `copy`, never `sync`. sync makes the remote match the source, so deleting
    the local copy afterwards would delete the uploaded one on the next run --
    silently destroying exactly the archive this exists to create.
    """
    log(f"    [{label}] uploading -> {destination}")
    result = subprocess.run(
        ["rclone", "copy", str(source), destination,
         "--transfers", "8", "--drive-chunk-size", "128M",
         "--stats", "30s", "--stats-one-line", "--retries", "3"],
        capture_output=True, text=True, check=False)

    combined = result.stdout + result.stderr
    if result.returncode == 0:
        return True, False
    if is_quota_error(combined):
        return False, True
    log(f"    [{label}] upload failed: {combined.strip()[-400:]}")
    return False, False


def verify_upload(source: Path, destination: str, label: str, log: Log) -> bool:
    """Confirm every local file arrived, before anything is deleted.

    rclone exiting zero is good evidence but not proof, and the next step is
    irreversible. `check` compares sizes and hashes both sides; running it costs
    seconds against a deletion that cannot be undone.
    """
    result = subprocess.run(["rclone", "check", str(source), destination, "--one-way"],
                            capture_output=True, text=True, check=False)
    if result.returncode == 0:
        return True
    log(f"    [{label}] verify FAILED - keeping local copy: "
        f"{(result.stderr or '').strip()[-300:]}")
    return False


def remote_index(remote: str) -> set[str]:
    """Every `SYMBOL/timeframe=X` pair already on the remote, in one call.

    Per-timeframe resume needs to know which individual timeframes arrived, not
    just which companies were started. Asking per company would be 523 network
    round trips at startup; one recursive listing two levels deep answers the
    same question once.
    """
    result = subprocess.run(
        ["rclone", "lsf", remote, "--dirs-only", "-R", "--max-depth", "2"],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return set()
    return {line.strip().rstrip("/").upper()
            for line in result.stdout.splitlines()
            if "/" in line and "TIMEFRAME=" in line.upper()}


class Uploader:
    """Uploads finished companies on a background thread.

    Building is CPU-bound and uploading is network-bound, so running them in
    sequence leaves one resource idle the whole time. Overlapping them means the
    next company builds while the previous one transfers, and the upload cost
    largely disappears into the build time.

    THE QUEUE IS BOUNDED, AND THAT IS THE IMPORTANT PART. If building outruns
    uploading -- likely, since the local disk is faster than a home connection --
    an unbounded queue would let completed datasets pile up faster than they are
    removed, and the disk fills. That is the exact failure this feature exists to
    prevent, arriving by a different route. A maxsize of 2 makes `submit` block
    once two companies are waiting, so the builder is throttled to roughly the
    upload rate and disk stays bounded at about three companies' worth.
    """

    def __init__(self, remote: str, log: Log, keep_local: bool, depth: int = 2) -> None:
        self.remote = remote
        self.log = log
        self.keep_local = keep_local
        self.queue: queue.Queue = queue.Queue(maxsize=depth)
        self.uploaded_bytes = 0
        self.reclaimed = 0
        self.failures = 0
        self.done: set[str] = set()
        # Set by the worker, read by the main loop between companies. Assignment
        # to a bool is atomic in CPython, so no lock is needed for this alone.
        self.quota_hit = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="uploader")
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                self.queue.task_done()
                return
            source, destination, label, size = item
            try:
                self._handle(source, destination, label, size)
            except Exception as error:  # noqa: BLE001 - a failed upload must not kill the thread
                self.log(f"    [{label}] upload thread error: "
                         f"{type(error).__name__}: {error}")
                self.failures += 1
            finally:
                self.queue.task_done()

    def _handle(self, source: Path, destination: str, label: str, size: int) -> None:
        ok, hit_quota = upload(source, destination, label, self.log)
        if hit_quota:
            self.quota_hit = True
            self.log(f"    [{label}] Drive daily limit reached - local copy kept")
            return
        if not ok:
            self.failures += 1
            self.log(f"    [{label}] upload failed - local copy kept")
            return

        self.uploaded_bytes += size
        self.done.add(label)
        # Verified before deleting. rclone exiting zero is good evidence; a hash
        # comparison is proof, and deletion cannot be undone.
        if self.keep_local:
            self.log(f"    [{label}] uploaded ({size / 1024 ** 3:.2f} GB), local copy kept")
        elif verify_upload(source, destination, label, self.log):
            shutil.rmtree(source, ignore_errors=True)
            self.reclaimed += size
            self.log(f"    [{label}] uploaded and verified, "
                     f"{size / 1024 ** 3:.2f} GB freed")

    def submit(self, source: Path, destination: str, label: str, size: int) -> None:
        """Queue one folder. Blocks when the queue is full -- that is the throttle."""
        if self.queue.full():
            self.log(f"    [{label}] waiting for uploads to catch up")
        self.queue.put((source, destination, label, size))

    def finish(self) -> None:
        self.queue.put(None)
        self.thread.join(timeout=7200)


def sibling_remote(remote: str, name: str) -> str:
    """`gdrive:a/companies` + "trained" -> `gdrive:a/trained`.

    Derived rather than configured so the two machines cannot be pointed at
    mismatched paths. A builder writing to one folder while the trainer marks
    completion in another would look like it was working, and the builder would
    rebuild every company forever.
    """
    base = remote.rstrip("/")
    return f"{base.rsplit('/', 1)[0]}/{name}" if "/" in base else f"{base}{name}"


def remote_listing(remote: str, dirs_only: bool = True) -> set[str]:
    command = ["rclone", "lsf", remote]
    if dirs_only:
        command.append("--dirs-only")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return set()
    return {line.strip().rstrip("/").removesuffix(".done").upper()
            for line in result.stdout.splitlines() if line.strip()}


def download_company(remote: str, symbol: str, data_dir: Path, log: Log) -> bool:
    source = f"{remote.rstrip('/')}/{symbol}"
    log(f"    [{symbol}] downloading from {source}")
    data_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["rclone", "copy", source, str(data_dir),
         "--transfers", "8", "--stats", "30s", "--stats-one-line", "--retries", "3"],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        log(f"    [{symbol}] download failed: {(result.stdout + result.stderr).strip()[-300:]}")
        return False
    return True


def purge_remote(remote: str, symbol: str, log: Log) -> bool:
    """Delete one company's dataset from the remote once its models exist.

    This is the step that keeps Drive from filling: the builder adds companies,
    the trainer removes them, and only the gap between the two is ever stored.

    It is also the only irreversible action in this file, so it is called from
    exactly one place -- after every model for the company is confirmed complete
    AND the models themselves have been copied somewhere else. Even then what is
    lost is a cache: the dataset rebuilds from MySQL.
    """
    target = f"{remote.rstrip('/')}/{symbol}"
    result = subprocess.run(["rclone", "purge", target],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        log(f"    [{symbol}] could not purge remote: {(result.stderr or '').strip()[-200:]}")
        return False
    log(f"    [{symbol}] removed from Drive - space freed for the builder")
    return True


def mark_trained(remote: str, symbol: str, log: Log) -> None:
    """Leave a marker so the builder does not rebuild a company already trained.

    Without it the builder, seeing the company gone from `companies/`, would
    treat it as never built and produce it again -- and the two machines would
    chase each other indefinitely, one creating what the other deletes.
    """
    trained_remote = sibling_remote(remote, "trained")
    marker = Path("/tmp") / f"{symbol}.done"
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    subprocess.run(["rclone", "copy", str(marker), trained_remote],
                   capture_output=True, text=True, check=False)
    marker.unlink(missing_ok=True)


def upload_models(models_dir: Path, symbol: str, remote: str, log: Log,
                  per_company: bool = True) -> bool:
    """Send one company's trained models to the remote, into its own folder.

    ONE FOLDER PER COMPANY, not one flat folder for everything. With 519
    companies across six timeframes this is 3,000+ files; a single directory
    holding all of them is slow to list on Drive, awkward to browse, and makes
    "did AXISBANK finish?" a question you answer by scrolling. A per-company
    folder makes it a question you answer by looking.

    ORDERING IS THE POINT OF THIS FUNCTION. Models are the only artefact in the
    pipeline that is not rebuildable in minutes -- the TFRecords regenerate from
    MySQL, the datasets are intermediates, but a trained model is hours of GPU.
    So it leaves the machine BEFORE anything is deleted, and the deletion is
    gated on this returning True.

    Verified, not just uploaded. rclone exiting zero is good evidence; a hash
    comparison is proof, and the next step is irreversible.
    """
    destination = (f"{remote.rstrip('/')}/{symbol}" if per_company
                   else sibling_remote(remote, "models"))

    # Every artefact for the company, not only the .keras: the report JSON is
    # what collect_results reads, the progress file is what resume reads, and a
    # model whose report was left behind cannot be compared with anything.
    result = subprocess.run(
        ["rclone", "copy", str(models_dir), destination,
         "--include", f"{symbol}_*", "--transfers", "4", "--retries", "3",
         "--stats", "30s", "--stats-one-line"],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        combined = (result.stdout + result.stderr).strip()
        if is_quota_error(combined):
            log(f"    [{symbol}] Drive daily limit reached - models kept locally")
        else:
            log(f"    [{symbol}] model upload failed: {combined[-300:]}")
        return False

    check = subprocess.run(
        ["rclone", "check", str(models_dir), destination, "--one-way",
         "--include", f"{symbol}_*"],
        capture_output=True, text=True, check=False)
    if check.returncode != 0:
        log(f"    [{symbol}] model upload could NOT be verified - keeping data: "
            f"{(check.stderr or '').strip()[-200:]}")
        return False

    log(f"    [{symbol}] models uploaded and verified -> {destination}")
    return True


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def reclaim(data_dir: Path, models_dir: Path, symbol: str,
            timeframes: list[str], epochs: int, log: Log) -> int:
    """Delete one company's TFRecords once its models are trained.

    TFRecords are intermediate, not output. Each window stores a 60x60x6 float
    image -- 86 KB -- so a single company across six timeframes is around 30 GB,
    and 519 of them is 5-8 TB. The models those files produce total about 6 GB.
    Keeping the inputs after the outputs exist costs a thousand times more disk
    than the results are worth, and they can be rebuilt from MySQL at any time.

    THE GUARD MATTERS MORE THAN THE DELETION. Removal happens only when every
    requested timeframe is genuinely complete, because a partially trained model
    resumes from its checkpoint and needs these files to do it. Deleting early
    would turn a resumable interruption into a rebuild -- silently, and only
    discovered on restart.

    Returns bytes reclaimed; zero if nothing was deleted.
    """
    if not data_dir.exists():
        return 0

    incomplete = [frame for frame in timeframes
                  if not is_complete(models_dir / f"{symbol}_{frame}.keras", epochs)
                  # A timeframe with no data was never trainable, so its absence
                  # is not unfinished work holding the deletion back.
                  and list(data_dir.glob(f"timeframe={frame}/**/split=train/*.tfrecord.gz"))]
    if incomplete:
        log(f"    keeping dataset: {', '.join(incomplete)} not finished")
        return 0

    freed = directory_size(data_dir)
    shutil.rmtree(data_dir, ignore_errors=True)
    log(f"    freed {freed / 1024 ** 3:.1f} GB (rebuildable from MySQL)")
    return freed


def run_stage(arguments: list[str], log: Log, timeout: int | None = None) -> bool:
    """Run one build or train as a child process. True if it succeeded.

    Output is streamed rather than captured so a detached run shows progress as
    it happens. A failure returns False instead of raising: one company with a
    broken table must not end a run that still has four hundred to go.
    """
    command = [sys.executable, "-m", *arguments]
    try:
        completed = subprocess.run(command, check=False, timeout=timeout)
        return completed.returncode == 0
    except subprocess.TimeoutExpired:
        log(f"    TIMEOUT after {timeout}s - moving on")
        return False
    except Exception as error:  # noqa: BLE001
        log(f"    ERROR launching stage: {type(error).__name__}: {error}")
        return False


def _remote_completion(remote: str, symbol: str, experiment: str,
                       timeframes: list[str], epochs: int, max_rows: int) -> tuple[bool, str]:
    """Return whether Drive proves this exact company run is complete."""
    target = f"{remote.rstrip('/')}/{symbol}/complete.json"
    result = subprocess.run(["rclone", "cat", target], capture_output=True,
                            text=True, check=False)
    if result.returncode != 0:
        return False, "no verified completion record"
    try:
        record = json.loads(result.stdout)
    except ValueError:
        return False, "invalid completion record"
    if record.get("schema") != COMPLETION_SCHEMA or record.get("status") != "complete":
        return False, "completion record is not final"
    if record.get("symbol") != symbol or record.get("experiment") != experiment:
        return False, "completion record belongs to a different run"
    try:
        completed_epochs = int(record.get("epochs", 0))
        completed_max_rows = int(record.get("max_rows", -1))
    except (TypeError, ValueError):
        return False, "completion record has invalid run settings"
    if completed_epochs < epochs:
        return False, "completion record has fewer epochs"
    if completed_max_rows != max_rows:
        return False, "completion record uses a different source-row limit"
    outcomes = record.get("timeframes")
    if not isinstance(outcomes, dict) or not all(frame in outcomes for frame in timeframes):
        return False, "completion record does not cover all requested timeframes"
    return True, "verified on Drive"


def get_remote_company_files(remote: str, symbol: str) -> set[str]:
    """Return filenames present in remote/<symbol>/ directory."""
    target = f"{remote.rstrip('/')}/{symbol}"
    result = subprocess.run(["rclone", "lsf", target, "--files-only"],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def sync_remote_progress_files(remote: str, symbol: str, models_dir: Path) -> bool:
    """Copy remote .progress.json files for symbol to local models_dir."""
    target = f"{remote.rstrip('/')}/{symbol}"
    models_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["rclone", "copy", target, str(models_dir),
         "--include", f"{symbol}_*.progress.json", "--retries", "2"],
        capture_output=True, text=True, check=False)
    return result.returncode == 0


def publish_completion(models_dir: Path, symbol: str, remote: str,
                       experiment: str, timeframes: list[str], epochs: int,
                       max_rows: int, log: Log,
                       remote_files: set[str] | None = None) -> bool:
    """Publish the final marker only after every model has reached an outcome."""
    outcomes: dict[str, dict] = {}
    for frame in timeframes:
        model_path = models_dir / f"{symbol}_{frame}.keras"
        progress_path = model_path.with_name(model_path.stem + ".progress.json")
        if not is_complete(model_path, epochs, remote_files) or not progress_path.exists():
            log(f"    [{symbol}] cannot publish completion: {frame} is not complete")
            return False
        try:
            state = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log(f"    [{symbol}] cannot publish completion: unreadable {progress_path.name}")
            return False
        has_model = model_path.exists() or (remote_files is not None and model_path.name in remote_files)
        outcomes[frame] = {"status": state.get("status"),
                           "model": model_path.name if has_model else None,
                           "progress": progress_path.name}

    record = {"schema": COMPLETION_SCHEMA, "status": "complete",
              "run_id": str(uuid.uuid4()),
              "created_at": datetime.now(timezone.utc).isoformat(),
              "symbol": symbol, "experiment": experiment, "epochs": epochs,
              "max_rows": max_rows,
              "timeframes": outcomes}
    marker = models_dir / f"{symbol}_complete.json"
    marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    target = f"{remote.rstrip('/')}/{symbol}/complete.json"
    copied = subprocess.run(["rclone", "copyto", str(marker), target,
                             "--retries", "3"], capture_output=True,
                            text=True, check=False)
    if copied.returncode != 0:
        log(f"    [{symbol}] completion marker upload failed: "
            f"{(copied.stderr or copied.stdout).strip()[-220:]}")
        return False
    verified, reason = _remote_completion(remote, symbol, experiment, timeframes, epochs, max_rows)
    if not verified:
        log(f"    [{symbol}] completion marker verification failed: {reason}")
        return False
    log(f"    [{symbol}] Drive completion verified")
    return True

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="full", help="Artifact folder name")
    parser.add_argument("--tables", default="",
                        help="Comma-separated tables. Omit to train every company in MySQL.")
    parser.add_argument("--timeframes", default=DEFAULT_TIMEFRAMES)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=0,
                        help="Passed to training when non-zero. Lower it on a small GPU, "
                             "raise it on a large one -- 128 suits 24 GB of VRAM and cuts "
                             "the step count four-fold against the default 32.")
    parser.add_argument("--cache", choices=("off", "memory", "disk"), default="off",
                        help="Passed to training. Caches the parsed dataset so epochs "
                             "2..N skip gzip decompression, which is the bottleneck on a "
                             "fast GPU. 'memory' needs RAM proportional to the split.")
    parser.add_argument("--cache-limit-gb", type=float, default=0,
                        help="Passed to training: the size above which --cache memory "
                             "falls back to disk.")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Cap source rows per symbol; zero keeps all")
    parser.add_argument("--start-from", type=int, default=1,
                        help="1-based company index to resume at. Rarely needed -- finished "
                             "models are skipped automatically.")
    parser.add_argument("--limit", type=int, default=0, help="Stop after N companies")
    parser.add_argument("--build-timeout", type=int, default=0,
                        help="Seconds before abandoning one company's dataset build")
    parser.add_argument("--build-only", action="store_true",
                        help="Build every company's TFRecords and stop. For splitting the "
                             "work across machines by STAGE rather than by company: one "
                             "builds, another trains. Note this keeps every dataset on "
                             "disk -- roughly 1.8 GB per company at 15m -- because nothing "
                             "has consumed them yet.")
    parser.add_argument("--upload", default="",
                        help="rclone remote to send each company's dataset to as it is "
                             "built, e.g. gdrive:branch-a/companies. Implies deleting the "
                             "local copy once the upload is VERIFIED, so a machine with "
                             "1 TB of disk can produce several TB of datasets.")
    parser.add_argument("--keep-local", action="store_true",
                        help="With --upload, keep the local copy after uploading")
    parser.add_argument("--check-remote", default="",
                        help="Consult this rclone remote to decide what is already built, "
                             "WITHOUT uploading anything. For when a separate tool -- "
                             "sync_to_drive.ps1 -- does the uploading. Without it, resume "
                             "is judged from local disk alone, so every folder that tool "
                             "uploaded and deleted looks unbuilt and gets built again.")
    parser.add_argument("--models-remote", default="",
                        help="rclone remote for TRAINED MODELS, e.g. "
                             "gdrive:branch-a/models. Each company gets its own "
                             "folder under it. Completes the per-company cycle: "
                             "build the dataset, train every timeframe, upload the "
                             "models, delete the dataset. The delete happens only "
                             "after the upload is VERIFIED, so a failed transfer "
                             "costs a retry rather than the work.")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete each company's TFRecords once all its models are "
                             "trained. Turns peak disk from several TB into ~30 GB. The "
                             "data rebuilds from MySQL if ever needed again.")
    parser.add_argument("--download", default="",
                        help="rclone remote holding datasets built elsewhere, e.g. "
                             "gdrive:branch-a/companies. Each company is downloaded, "
                             "trained, its models copied to <remote>/../models, and then "
                             "REMOVED FROM THE REMOTE so the builder machine has room to "
                             "keep going. Pair with --build-only --upload on the other PC.")
    parser.add_argument("--no-purge", action="store_true",
                        help="With --download, leave datasets on the remote after training. "
                             "Safer, but the remote then grows without limit.")
    parser.add_argument("--wait-for-data", type=int, default=0,
                        help="With --download, seconds to wait for a company to appear on "
                             "the remote before giving up on it. Lets the trainer run ahead "
                             "of the builder without exiting. 0 means skip immediately.")
    parser.add_argument("--jobs", type=int, default=0,
                        help="Companies to process in parallel. 0 auto-detects. The build "
                             "is single-threaded per company, so on a 20-core CPU a "
                             "sequential run uses one core; this is where the speedup is. "
                             "Each worker is a separate process using ~2 GB, so the ceiling "
                             "is RAM, not cores. Ignored without --build-only unless you "
                             "raise it deliberately: parallel TRAINING shares one GPU and "
                             "will run out of VRAM.")
    parser.add_argument("--status", action="store_true",
                        help="Report what is done and what remains, then exit")
    arguments = parser.parse_args()

    # Before artifacts_root(), which consults ARTIFACTS_DIR. A no-op in the
    # container, where run_docker already passed everything through -e.
    apply_env_file()

    root = artifacts_root() / arguments.experiment
    models_dir = root / "models"
    # See app/artifacts.py: `artifacts` is a WSL symlink here, so a plain mkdir
    # fails from Windows with an error that says nothing about why.
    try:
        ensure_directory(models_dir)
    except NotADirectoryError as error:
        print(f"cannot set up the run:\n\n{error}", file=sys.stderr)
        return 2

    log = Log(root / "train-all.log")
    timeframes = [frame.strip() for frame in arguments.timeframes.split(",") if frame.strip()]

    companies = load_companies(arguments.tables or None, arguments.download)
    if arguments.limit:
        companies = companies[:arguments.start_from - 1 + arguments.limit]

    total_models = len(companies) * len(timeframes)

    # --status is separate from the run because "how far along am I?" is asked
    # from a different window while the job is running, and must never disturb it.
    if arguments.status:
        done = pending = 0
        for company in companies:
            for frame in timeframes:
                path = models_dir / f"{safe_name(company['symbol'])}_{frame}.keras"
                if is_complete(path, arguments.epochs):
                    done += 1
                else:
                    pending += 1
        print(f"experiment : {arguments.experiment}")
        print(f"companies  : {len(companies)}")
        print(f"timeframes : {', '.join(timeframes)}")
        print(f"models     : {done} complete, {pending} remaining of {total_models}")
        if total_models:
            print(f"progress   : {100 * done / total_models:.1f}%")
        return 0

    # Reach the models remote BEFORE training anything.
    #
    # Without this the first failure arrives after a company has already been
    # built and trained -- half an hour of GPU, then "unknown remote". Worse,
    # every company after it would train, fail to upload, and keep its dataset,
    # so the disk fills anyway and the whole point of the cycle is lost.
    #
    # `rclone mkdir` rather than `lsd`: it both proves the remote is configured
    # and creates the destination, so the first upload is not also the first
    # test of whether the path exists.
    if arguments.models_remote:
        probe = subprocess.run(["rclone", "mkdir", arguments.models_remote],
                               capture_output=True, text=True, check=False)
        if probe.returncode != 0:
            print(f"cannot reach the models remote {arguments.models_remote}:\n"
                  f"  {(probe.stderr or probe.stdout).strip()[-300:]}\n"
                  f"  Check `rclone listremotes` and the path spelling. Nothing "
                  f"has been built.", file=sys.stderr)
            return 2

    # Parallelism is bounded by MEMORY, not by cores. Each worker runs a builder
    # subprocess holding a company's full price history plus the arrays it is
    # writing -- roughly 2 GB. On a 16 GB machine four workers is comfortable and
    # eight would swap, which is far slower than running sequentially.
    #
    # Training is left sequential by default however many cores exist: the
    # workers would share one GPU, and two TensorFlow processes on a 6 GB card
    # fail with an out-of-memory error partway in rather than up front.
    jobs = arguments.jobs
    if jobs <= 0:
        cores = os.cpu_count() or 4
        jobs = max(1, min(4, cores // 4)) if arguments.build_only else 1
    if jobs > 1 and not arguments.build_only:
        log(f"warning: --jobs {jobs} with training enabled - "
            f"parallel workers share one GPU and may exhaust VRAM")

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    log("=" * 70)
    log(f"train_all  experiment={arguments.experiment}  companies={len(companies)}  "
        f"timeframes={','.join(timeframes)}  epochs={arguments.epochs}")
    log(f"artifacts  {root.resolve()}")
    if arguments.models_remote:
        log(f"per-company cycle: build -> train -> upload to "
            f"{arguments.models_remote}/<SYMBOL> -> delete dataset")
        log("datasets are deleted only after their models are verified on the remote")
    log("Safe to stop at any time. Re-run this exact command to continue.")
    log("=" * 70)

    started = time.time()
    trained = skipped = failed = 0
    reclaimed = 0
    uploaded_bytes = 0
    quota_reached = False

    # Fetched once, not per company: 523 network round trips at startup would be
    # slow and pointless, since nothing else is writing to the remote.
    already_uploaded: set[str] = set()
    uploaded_frames: set[str] = set()
    finished_elsewhere: set[str] = set()
    uploader: Uploader | None = None

    # --check-remote answers the same question as --upload ("what is already
    # done?") without the second half ("send it"). Both consult the same remote,
    # so the resume logic below is written against `survey_remote` and does not
    # care which flag supplied it.
    survey_remote = arguments.upload or arguments.check_remote
    if survey_remote:
        already_uploaded = remote_companies(survey_remote, log)
        uploaded_frames = remote_index(survey_remote)
        finished_elsewhere |= remote_listing(sibling_remote(survey_remote, "trained"),
                                             dirs_only=False)
        already_uploaded |= finished_elsewhere
        log(f"already on remote: {len(uploaded_frames)} timeframes across "
            f"{len(already_uploaded)} companies "
            f"({len(finished_elsewhere)} already trained and purged)")

    if arguments.upload:
        # Queue depth follows the worker count. With four builders finishing at
        # once, a depth of two would block three of them immediately and undo the
        # parallelism; deeper than the worker count just lets datasets accumulate
        # on disk without making anything faster.
        uploader = Uploader(arguments.upload, log, arguments.keep_local,
                            depth=max(2, jobs))
        log("uploads run in the background while the next company builds")

    # Counters are touched from several worker threads once --jobs > 1.
    # Increments of a Python int are not atomic (read, add, store), so parallel
    # workers would lose updates and the final tally would quietly under-report.
    tally_lock = threading.Lock()

    def bump(**changes: int) -> None:
        nonlocal trained, skipped, failed, reclaimed
        with tally_lock:
            trained += changes.get("trained", 0)
            skipped += changes.get("skipped", 0)
            failed += changes.get("failed", 0)
            reclaimed += changes.get("reclaimed", 0)

    def report_progress() -> None:
        with tally_lock:
            finished = trained + skipped + failed
        if not finished:
            return
        elapsed = time.time() - started
        remaining = (total_models - finished) * (elapsed / finished)
        log(f"    progress: {finished}/{total_models}, "
            f"~{remaining / 3600:.1f}h remaining at this rate")

    def train_company(index: int, company: dict, symbol: str,
                      data_dir: Path, outstanding: list[str],
                      remote_files: set[str] | None = None) -> None:
        """Train one company's models, then release its dataset.

        Shared by both paths -- data built locally, and data pulled from a
        remote -- so the two cannot drift apart in what "finished" means.
        """
        for frame in outstanding:
            if _stopping:
                break
            model_path = models_dir / f"{symbol}_{frame}.keras"

            # A timeframe with too little history produces no shards. That is an
            # expected outcome for 1d on a recently listed company, not an error,
            # so it is detected here rather than left to fail inside training.
            shards = list(data_dir.glob(f"timeframe={frame}/**/split=train/*.tfrecord.gz"))
            if not shards:
                log(f"    [{symbol}] {frame}: no training shards (too few bars) - skip")
                bump(skipped=1)
                continue

            train = ["app.phase1_training",
                     "--data-dir", str(data_dir),
                     "--timeframe", frame,
                     "--experiment", arguments.experiment,
                     "--output", str(model_path),
                     "--epochs", str(arguments.epochs)]
            if arguments.batch_size:
                train += ["--batch-size", str(arguments.batch_size)]
            if arguments.cache != "off":
                train += ["--cache", arguments.cache]
            if arguments.cache_limit_gb:
                train += ["--cache-limit-gb", str(arguments.cache_limit_gb)]

            log(f"    [{symbol}] training {frame} -> {model_path.name}")
            if run_stage(train, log):
                bump(trained=1)
                # "done" alone is not enough. The trainer exits 0 in three very
                # different situations -- a good model, a model that lost to the
                # trivial baseline, and a refusal to train at all -- and a log
                # that renders them identically is how a run of three thousand
                # models produces no usable information about which is which.
                log(f"    [{symbol}] {frame} {outcome(model_path)}")
            else:
                bump(failed=1)
                log(f"    [{symbol}] {frame} FAILED - continuing")

        # Everything below releases storage, so it runs only when there is
        # genuinely nothing left to do for this company. `reclaim` re-checks the
        # same condition independently -- deliberate duplication, because the
        # cost of being wrong is deleting data a resume needed.
        complete = all(is_complete(models_dir / f"{symbol}_{frame}.keras", arguments.epochs, remote_files)
                       or not list(data_dir.glob(f"timeframe={frame}/**/split=train/*.tfrecord.gz"))
                       for frame in timeframes)

        # --- ship the models, then release the disk ---------------------------
        #
        # This is the third and fourth step of the per-company cycle: build,
        # train, UPLOAD, DELETE. It runs for a plain local run as well as for
        # --download, so one command takes a company from MySQL to a model on
        # Drive and leaves nothing behind.
        #
        # The gate is deliberate and one-directional: TFRecords are deleted ONLY
        # when the models are verified on the remote. A failed upload keeps the
        # data, so the next run retrains rather than discovering that both the
        # model and the dataset are gone.
        uploaded = False
        if arguments.models_remote and complete and not _stopping:
            uploaded = upload_models(models_dir, symbol, arguments.models_remote, log)
            if uploaded:
                uploaded = publish_completion(models_dir, symbol, arguments.models_remote,
                                              arguments.experiment, timeframes, arguments.epochs,
                                              arguments.max_rows, log, remote_files)
            if not uploaded:
                log(f"    [{symbol}] keeping TFRecords - models are not safely off "
                    f"this machine yet")

        if arguments.download and complete and not _stopping:
            # Models leave the machine BEFORE any data is deleted. They are the
            # only artefact here that is not rebuildable in minutes.
            if uploaded or upload_models(models_dir, symbol, arguments.download, log,
                                         per_company=True):
                mark_trained(arguments.download, symbol, log)
                if not arguments.no_purge:
                    purge_remote(arguments.download, symbol, log)
            else:
                log(f"    [{symbol}] models not uploaded - leaving remote data in place")

        # Deleting the dataset is the last step and it is CONDITIONAL on the
        # models being somewhere else. --cleanup means "I accept losing the
        # TFRecords, they rebuild from MySQL"; --models-remote means "delete them
        # once the models are verified on Drive". The second is not allowed to
        # imply the first when the upload failed, which is why `uploaded` is
        # checked rather than `arguments.models_remote`.
        release = (arguments.cleanup
                   or arguments.download
                   or (arguments.models_remote and uploaded))
        if release and not _stopping:
            bump(reclaimed=reclaim(data_dir, models_dir, symbol, timeframes,
                                   arguments.epochs, log))

        report_progress()

    def process_company(index: int, company: dict) -> None:
        nonlocal quota_reached

        if _stopping or quota_reached:
            return

        symbol = safe_name(company["symbol"])

        # This runs before data_dir and before the builder. A valid completion
        # marker means every requested timeframe was uploaded and verified.
        # Missing, stale, or malformed markers never cause a skip.
        remote_files = set()
        if arguments.models_remote and not arguments.build_only:
            remote_done, remote_reason = _remote_completion(
                arguments.models_remote, symbol, arguments.experiment, timeframes,
                arguments.epochs, arguments.max_rows)
            if remote_done:
                bump(skipped=len(timeframes))
                log(f"[{index}/{len(companies)}] {symbol}: {remote_reason} - skip before TFRecords")
                return

            # Company-level completion marker is missing or incomplete.
            # Inspect per-timeframe remote artifacts to avoid rebuilding/retraining
            # already finished timeframes.
            remote_files = get_remote_company_files(arguments.models_remote, symbol)
            if remote_files:
                sync_remote_progress_files(arguments.models_remote, symbol, models_dir)

        # Present on the remote means done, even with nothing on this disk --
        # the resume path after upload-then-delete.
        #
        # In build-only mode this is deliberately NOT a company-level check.
        # Uploads happen per timeframe, so a company appears on the remote as
        # soon as its FIRST timeframe lands. Skipping on that would abandon the
        # other five and leave a permanent hole that nothing ever revisits. The
        # per-timeframe check below decides instead.
        #
        # `finished_elsewhere` is different: it means the training machine has
        # trained this company and purged its data, so there is genuinely
        # nothing left to do.
        if symbol in finished_elsewhere:
            bump(skipped=len(timeframes))
            log(f"[{index}/{len(companies)}] {symbol}: trained elsewhere - skip")
            return
        if survey_remote and not arguments.build_only and symbol in already_uploaded:
            bump(skipped=len(timeframes))
            log(f"[{index}/{len(companies)}] {symbol}: already on remote - skip")
            return
        # One dataset folder per company. The trainer globs
        # timeframe=X/**/split=Y, which would silently merge every company's
        # windows into one dataset if they shared a folder -- producing a general
        # model while the log claimed to be training a per-company one.
        data_dir = root / "companies" / symbol / "tfrecords"

        # In build-only mode "done" means the dataset exists, not the model --
        # there is no model to check. Judged by the presence of training shards
        # rather than a flag file, so a build interrupted midway is retried
        # (the builder itself skips the chunks it already finished) while a
        # finished one is left alone.
        if arguments.build_only:
            # A timeframe already on the remote is done, even though nothing for
            # it is on this disk -- it was uploaded and deleted. Checked per
            # timeframe rather than per company so an interrupted company resumes
            # at the timeframe it reached instead of rebuilding all six.
            outstanding = [
                frame for frame in timeframes
                if f"{symbol}/TIMEFRAME={frame}".upper() not in uploaded_frames
                and not list(data_dir.glob(
                    f"timeframe={frame}/**/split=train/*.tfrecord.gz"))]
        else:
            outstanding = [frame for frame in timeframes
                           if not is_complete(models_dir / f"{symbol}_{frame}.keras",
                                              arguments.epochs, remote_files)]
        if not outstanding:
            bump(skipped=len(timeframes))
            log(f"[{index}/{len(companies)}] {symbol}: all {len(timeframes)} models complete - skip")
            if arguments.models_remote and not _stopping:
                publish_completion(models_dir, symbol, arguments.models_remote,
                                   arguments.experiment, timeframes, arguments.epochs,
                                   arguments.max_rows, log, remote_files)
            # Also catches companies finished before --cleanup was in use, so
            # adding the flag to an in-progress run reclaims the earlier ones too.
            if arguments.cleanup:
                bump(reclaimed=reclaim(data_dir, models_dir, symbol, timeframes,
                                       arguments.epochs, log))
            return

        log("")
        log(f"[{index}/{len(companies)}] {symbol}  (company {company['id']}, "
            f"table {company['table']})  todo: {', '.join(outstanding)}")

        # --- pull mode: the dataset was built on another machine --------------
        if arguments.download:
            have_local = any(data_dir.glob("timeframe=*/**/split=train/*.tfrecord.gz"))
            if not have_local:
                deadline = time.time() + arguments.wait_for_data
                while True:
                    if symbol in remote_listing(arguments.download):
                        break
                    if time.time() >= deadline or _stopping:
                        log(f"    [{symbol}] not on the remote yet - skipping for now")
                        bump(skipped=len(outstanding))
                        return
                    # The builder has not reached this company. Waiting rather
                    # than failing lets both machines run continuously without
                    # anyone coordinating them.
                    log(f"    [{symbol}] waiting for the builder ...")
                    time.sleep(60)
                if not download_company(arguments.download, symbol, data_dir, log):
                    bump(failed=len(outstanding))
                    return

            train_company(index, company, symbol, data_dir, outstanding, remote_files)
            return

        # In build-only mode each timeframe is built by its own invocation and
        # handed to the uploader the moment it lands, rather than building all
        # six and uploading the company as one block. A full company is 10-17 GB
        # and takes over half an hour, during which the network sits idle and
        # every finished timeframe waits on the slowest one. Per-timeframe
        # uploads start transferring within minutes and overlap the rest of the
        # build.
        #
        # The cost is one extra MySQL read per timeframe -- a few seconds against
        # tens of minutes of otherwise idle uplink.
        if arguments.build_only:
            for frame in outstanding:
                if _stopping or quota_reached:
                    break

                build = ["app.phase1_tfrecord_builder",
                         "--tables", company["table"],
                         "--timeframes", frame,
                         "--experiment", arguments.experiment,
                         "--output", str(data_dir)]
                if arguments.max_rows:
                    build += ["--max-rows", str(arguments.max_rows)]

                log(f"    [{symbol}] building {frame}")
                if not run_stage(build, log, arguments.build_timeout or None):
                    log(f"    [{symbol}] {frame} build FAILED - continuing")
                    bump(failed=1)
                    continue

                frame_dir = data_dir / f"timeframe={frame}"
                if not frame_dir.exists():
                    log(f"    [{symbol}] {frame}: no data produced (too few bars) - skip")
                    bump(skipped=1)
                    continue

                size = directory_size(frame_dir)
                bump(trained=1)
                log(f"    [{symbol}] {frame} built, {size / 1024 ** 3:.2f} GB")

                # Uploaded as its own folder so it can be deleted independently.
                # Sending the whole company folder each time would re-scan and
                # re-verify timeframes already transferred.
                #
                # Without an uploader the folder simply stays on disk for
                # sync_to_drive.ps1 to collect later -- which is why the loop
                # runs either way: each timeframe folder is finished and
                # collectable as soon as it is written, rather than all six
                # appearing together half an hour later.
                if uploader is not None:
                    destination = f"{arguments.upload.rstrip('/')}/{symbol}/timeframe={frame}"
                    uploader.submit(frame_dir, destination, f"{symbol} {frame}", size)
                    if uploader.quota_hit:
                        quota_reached = True

                report_progress()
            return

        # The build is resumable and skips completed chunks, so re-running it for
        # a partially built company is cheap and is the simplest correct thing.
        build = ["app.phase1_tfrecord_builder",
                 "--tables", company["table"],
                 "--timeframes", ",".join(outstanding),
                 "--experiment", arguments.experiment,
                 "--output", str(data_dir)]
        if arguments.max_rows:
            build += ["--max-rows", str(arguments.max_rows)]

        log(f"    [{symbol}] building dataset -> {data_dir}")
        if not run_stage(build, log, arguments.build_timeout or None):
            log(f"    [{symbol}] build FAILED - skipping its models")
            bump(failed=len(outstanding))
            return

        train_company(index, company, symbol, data_dir, outstanding, remote_files)

    # --- drive the companies ------------------------------------------------
    #
    # Threads rather than processes: each worker spends its life inside
    # subprocess.run() waiting on a child, where the GIL is released. The real
    # parallelism happens in those child processes, one per company build.
    pending = [(index, company) for index, company in enumerate(companies, start=1)
               if index >= arguments.start_from]

    if jobs == 1:
        for index, company in pending:
            if _stopping or quota_reached:
                break
            process_company(index, company)
    else:
        log(f"running {jobs} companies in parallel")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(process_company, index, company): index
                       for index, company in pending}
            for future in as_completed(futures):
                # Re-raised here rather than swallowed: an exception escaping a
                # worker means a bug in this file, and silently dropping it would
                # leave a company missing from the output with no trace anywhere.
                try:
                    future.result()
                except Exception as error:  # noqa: BLE001
                    log(f"worker error: {type(error).__name__}: {error}")
                    bump(failed=1)
                if _stopping or quota_reached:
                    # Cancels only what has not started. Companies already
                    # building run to completion, which is what makes their
                    # partial work resumable rather than wasted.
                    for remaining_future in futures:
                        remaining_future.cancel()
                    break

    # Drain before reporting. Exiting with uploads still in flight would kill the
    # daemon thread mid-transfer, leaving a partial folder on Drive that the next
    # run would see in the directory listing and skip as complete -- a silent
    # hole in the archive, discovered only when training fails on it much later.
    if uploader is not None:
        pending = uploader.queue.qsize()
        if pending:
            log(f"waiting for {pending} upload(s) to finish ...")
        uploader.finish()
        uploaded_bytes += uploader.uploaded_bytes
        reclaimed += uploader.reclaimed
        failed += uploader.failures
        quota_reached = quota_reached or uploader.quota_hit

    log("")
    log("=" * 70)
    log(f"{'STOPPED' if _stopping else 'FINISHED'}: "
        f"{trained} trained, {skipped} skipped, {failed} failed "
        f"in {(time.time() - started) / 3600:.1f}h")
    if reclaimed:
        log(f"disk reclaimed: {reclaimed / 1024 ** 3:.1f} GB of TFRecords")
    if uploaded_bytes:
        log(f"uploaded this session: {uploaded_bytes / 1024 ** 3:.1f} GB "
            f"(Drive allows 750 GB per 24h)")
    if quota_reached:
        log("")
        log("GOOGLE DRIVE DAILY LIMIT REACHED (750 GB per 24h, per account).")
        log("This is not an error. Companies not yet uploaded are still on disk.")
        log("Re-run the same command in ~24 hours; what is already on Drive is skipped.")
    log(f"models: {models_dir.resolve()}")
    if _stopping:
        log("Re-run the same command to continue from here.")
    log("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




