"""Branch A preflight -- prove the wiring before trusting a run.

This module answers one question: *on this machine, right now, can Branch A
reach everything it needs, and does what it writes actually land on the host?*

It is deliberately NOT a unit test. Unit tests check logic with the outside
world stubbed out. Everything that breaks when Branch A moves to a second PC is
precisely the part unit tests stub: the GPU passthrough, the MySQL address, the
bind mount. Those fail at the boundary, and they fail in ways that look like
success -- TensorFlow registering zero GPUs and training on CPU for nine hours,
a container writing artifacts to its own overlay filesystem where they vanish
on exit.

Design rules, each one earned:

* No check aborts the others. A failure report that stops at the first problem
  costs a round trip per problem; on a machine you are configuring remotely
  that is the difference between one message and five.
* Every failure prints what was ATTEMPTED, not just that it failed. "could not
  connect to MySQL" is useless; "tried 172.17.0.1:3306 as user branch_a_reader,
  DNS ok, TCP refused" tells you what to change.
* The artifact check writes a real file and then verifies it is on a mount that
  comes from outside the container. Checking `os.access(path, W_OK)` would pass
  happily while writing into the container's own layer -- which is exactly the
  failure being tested for, since that layer is deleted with `--rm`.

Usage:
    python -m app.preflight
    python -m app.preflight --table AXISBANK --timeframe 15m
    python -m app.preflight --artifacts /branch-a/artifacts --json-only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
SKIP = "SKIP"

_MARK = {PASS: "[ ok ]", FAIL: "[FAIL]", WARN: "[warn]", SKIP: "[skip]"}


class Report:
    """Accumulates results so every check runs even after one fails."""

    def __init__(self, quiet: bool = False) -> None:
        self.checks: list[dict] = []
        self.quiet = quiet
        self.started = time.time()

    def add(self, section: str, name: str, status: str,
            detail: str = "", fix: str = "", data: dict | None = None) -> str:
        entry = {"section": section, "check": name, "status": status, "detail": detail}
        if fix:
            entry["fix"] = fix
        if data:
            entry["data"] = data
        self.checks.append(entry)
        if not self.quiet:
            print(f"  {_MARK[status]} {name}" + (f": {detail}" if detail else ""), flush=True)
            if fix and status in (FAIL, WARN):
                for line in fix.splitlines():
                    print(f"         -> {line}", flush=True)
        return status

    def section(self, title: str) -> None:
        if not self.quiet:
            print(f"\n{title}\n{'-' * len(title)}", flush=True)

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c["status"] == status)

    @property
    def ok(self) -> bool:
        return self.count(FAIL) == 0


def guard(report: Report, section: str, name: str, fix: str = ""):
    """Run a check body, turning an unexpected exception into a FAIL line.

    An uncaught traceback here would abort the remaining checks, which defeats
    the whole point of the report.
    """
    def decorator(function):
        try:
            return function()
        except Exception as error:  # noqa: BLE001 - a preflight must not crash
            report.add(section, name, FAIL,
                       f"{type(error).__name__}: {error}", fix,
                       {"traceback": traceback.format_exc(limit=4)})
            return None
    return decorator


# --------------------------------------------------------------------------
# 1. Runtime
# --------------------------------------------------------------------------

def in_container() -> bool:
    if Path("/.dockerenv").exists():
        return True
    try:
        return "docker" in Path("/proc/1/cgroup").read_text() or \
               "containerd" in Path("/proc/1/cgroup").read_text()
    except OSError:
        return False


def check_runtime(report: Report) -> None:
    report.section("1. Runtime")
    report.add("runtime", "python", PASS,
               f"{platform.python_version()} at {sys.executable}")
    report.add("runtime", "platform", PASS,
               f"{platform.system()} {platform.release()} ({platform.machine()})")
    report.add("runtime", "container", PASS if in_container() else WARN,
               "running inside a container" if in_container()
               else "NOT inside a container -- running on the host directly",
               "" if in_container() else
               "This is fine for a host-side check, but it does not test the\n"
               "container wiring. Run it through run_docker.sh to do that.")
    report.add("runtime", "working directory", PASS, os.getcwd())
    report.add("runtime", "sys.path[0]", PASS, sys.path[0] or "(empty)")


# --------------------------------------------------------------------------
# 2. Imports -- the "path link"
# --------------------------------------------------------------------------

APP_MODULES = [
    "app.tfrecord_builder",
    "app.tactical_features",
    "app.contextual_tfrecord_builder",
    "app.phase1_tfrecord_builder",
    "app.phase1_diagnostics",
    "app.phase1_training",
    "app.phase1_predict",
]


def check_imports(report: Report) -> None:
    report.section("2. Imports and module paths")
    import importlib

    for name in ("numpy", "pandas", "mysql.connector", "tensorflow"):
        def _import(name=name):
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "unknown")
            return report.add("imports", name, PASS, f"{version}")
        guard(report, "imports", name,
              "Missing from the image. Add it to requirements-docker.txt and rebuild.")(_import)

    # The app modules matter more than the libraries: an import failure here is
    # almost always a path problem (wrong WORKDIR, source not copied, missing
    # __init__.py) and it is the single most common way a working pipeline
    # breaks when it moves machines.
    for name in APP_MODULES:
        def _import(name=name):
            module = importlib.import_module(name)
            return report.add("imports", name, PASS, Path(module.__file__).as_posix())
        guard(report, "imports", name,
              "The app package is not importable from the current working\n"
              "directory. Inside the container the command must run with\n"
              "-w /branch-a and app/ must contain __init__.py.")(_import)


# --------------------------------------------------------------------------
# 3. GPU
# --------------------------------------------------------------------------

def check_gpu(report: Report, require_gpu: bool) -> None:
    report.section("3. GPU")

    def _gpu():
        import tensorflow as tf

        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            report.add("gpu", "devices visible", FAIL if require_gpu else WARN,
                       "TensorFlow sees 0 GPUs -- work would run on CPU",
                       "Run the container with --gpus all, and confirm the host has\n"
                       "the NVIDIA Container Toolkit installed:\n"
                       "  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi\n"
                       "On Windows this means Docker Desktop with the WSL2 backend and\n"
                       "a current NVIDIA driver on Windows (not inside WSL).")
            return

        report.add("gpu", "devices visible", PASS,
                   f"{len(devices)}: {[d.name for d in devices]}")

        # Listing a device is not the same as being able to use it. A driver or
        # cuDNN mismatch shows up only when a kernel actually launches, so run
        # one. Cheap, and it converts a class of silent hour-long failures into
        # an immediate error.
        with tf.device("/GPU:0"):
            a = tf.random.normal((512, 512))
            result = float(tf.reduce_sum(tf.matmul(a, a)).numpy())
        report.add("gpu", "matmul on GPU:0", PASS,
                   f"executed, checksum {result:.4g}",
                   data={"devices": [d.name for d in devices]})

        details = tf.config.experimental.get_device_details(devices[0])
        if details:
            report.add("gpu", "device details", PASS, json.dumps(details, default=str))

    guard(report, "gpu", "tensorflow gpu",
          "TensorFlow imported but the GPU path failed. Usually a driver/cuDNN\n"
          "mismatch, or --gpus all missing on the docker run command.")(_gpu)


# --------------------------------------------------------------------------
# 4. MySQL -- the "data link"
# --------------------------------------------------------------------------

MYSQL_VARS = ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_PORT", "BRANCH_A_MYSQL_DATABASE",
              "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")


def default_gateway() -> str | None:
    """The container's route to its host, read from the kernel routing table."""
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 2 and fields[1] == "00000000":
                packed = int(fields[2], 16)
                return ".".join(str((packed >> shift) & 0xFF) for shift in (0, 8, 16, 24))
    except OSError:
        pass
    return None


def mysql_host_advice(host: str) -> str:
    gateway = default_gateway()
    lines = []
    if host in ("localhost", "127.0.0.1", "::1"):
        lines.append("Inside a container, 'localhost' means the CONTAINER, not your PC.")
        lines.append("If MySQL runs on the host machine, use one of:")
        lines.append("  BRANCH_A_MYSQL_HOST=host.docker.internal   (Docker Desktop, Win/Mac)")
        if gateway:
            lines.append(f"  BRANCH_A_MYSQL_HOST={gateway}                (this container's gateway)")
        lines.append("  ...or run the container with --network host (Linux only).")
    else:
        lines.append(f"Checked {host!r}. If MySQL is on the other PC, confirm:")
        lines.append("  - MySQL bind-address allows remote connections (not 127.0.0.1)")
        lines.append("  - port 3306 is open in the firewall")
        lines.append("  - the user is granted from this machine's address, not just 'localhost'")
        if gateway:
            lines.append(f"  - this container's gateway to its host is {gateway}")
    return "\n".join(lines)


def check_mysql(report: Report) -> "object | None":
    report.section("4. MySQL data link")

    missing = [name for name in MYSQL_VARS[:1] + MYSQL_VARS[2:] if not os.environ.get(name)]
    host = os.environ.get("BRANCH_A_MYSQL_HOST", "")
    port = int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306"))
    database = os.environ.get("BRANCH_A_MYSQL_DATABASE", "")
    user = os.environ.get("BRANCH_A_MYSQL_USER", "")

    # Print the target BEFORE trying it. If the connection hangs, this line is
    # the only evidence of what it was hanging on.
    report.add("mysql", "target", PASS if not missing else FAIL,
               f"{user}@{host}:{port}/{database} "
               f"(password {'set' if os.environ.get('BRANCH_A_MYSQL_PASSWORD') else 'NOT SET'})",
               "" if not missing else
               f"Missing environment variables: {', '.join(missing)}\n"
               "Set them in branch-a/.env (see .env.example) or pass -e on docker run.")
    if missing:
        return None

    def _resolve():
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        addresses = sorted({info[4][0] for info in infos})
        return report.add("mysql", "dns resolve", PASS, f"{host} -> {', '.join(addresses)}")

    guard(report, "mysql", "dns resolve",
          mysql_host_advice(host))(_resolve)

    def _tcp():
        with socket.create_connection((host, port), timeout=10):
            pass
        return report.add("mysql", "tcp connect", PASS, f"{host}:{port} accepted a connection")

    guard(report, "mysql", "tcp connect", mysql_host_advice(host))(_tcp)

    connection = None

    def _connect():
        nonlocal connection
        import mysql.connector

        connection = mysql.connector.connect(
            host=host, port=port, database=database, user=user,
            password=os.environ["BRANCH_A_MYSQL_PASSWORD"], connection_timeout=15,
        )
        cursor = connection.cursor()
        cursor.execute("SELECT VERSION(), DATABASE(), CURRENT_USER()")
        version, current_db, current_user = cursor.fetchone()
        return report.add("mysql", "authenticate", PASS,
                          f"server {version}, database {current_db}, session user {current_user}")

    guard(report, "mysql", "authenticate",
          "TCP reached the server but the login was rejected or the database is\n"
          "missing. Check BRANCH_A_MYSQL_USER / _PASSWORD / _DATABASE, and that\n"
          "the grant covers connections from this address.")(_connect)

    if connection is None:
        return None

    def _tables():
        cursor = connection.cursor()
        cursor.execute("SHOW TABLES")
        names = [row[0] for row in cursor.fetchall()]
        if not names:
            return report.add("mysql", "tables", FAIL,
                              f"database {database} has 0 tables",
                              "Connected to the wrong database, or the data was never\n"
                              "imported on this machine.")
        preview = ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")
        return report.add("mysql", "tables", PASS, f"{len(names)} tables: {preview}",
                          data={"table_count": len(names), "sample": names[:25]})

    guard(report, "mysql", "tables", "")(_tables)
    return connection


# --------------------------------------------------------------------------
# 5. Artifacts -- proving output lands OUTSIDE the container
# --------------------------------------------------------------------------

def mount_for(path: Path) -> dict | None:
    """The mount entry that `path` falls under, from /proc/self/mountinfo.

    The longest matching mount point wins, which is what the kernel does: a bind
    mount at /branch-a/artifacts must beat the root filesystem entry at /.
    """
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    resolved = str(path.resolve())
    best = None
    for line in lines:
        try:
            left, right = line.split(" - ", 1)
            fields = left.split()
            mount_point = fields[4]
            source_within = fields[3]
            filesystem_type, source = right.split()[0], right.split()[1]
        except (ValueError, IndexError):
            continue
        if resolved == mount_point or resolved.startswith(mount_point.rstrip("/") + "/"):
            if best is None or len(mount_point) > len(best["mount_point"]):
                best = {"mount_point": mount_point, "fstype": filesystem_type,
                        "source": source, "root": source_within}
    return best


def check_artifacts(report: Report, artifacts: Path) -> Path | None:
    report.section("5. Output path (artifacts must land outside the container)")

    def _create():
        artifacts.mkdir(parents=True, exist_ok=True)
        return report.add("artifacts", "directory", PASS, artifacts.resolve().as_posix())

    if guard(report, "artifacts", "directory",
             f"Could not create {artifacts}. Check the -v mount and its permissions.")(_create) is None:
        return None

    mount = mount_for(artifacts)
    if mount is None:
        report.add("artifacts", "mount", WARN, "no /proc/self/mountinfo (not Linux?)")
    else:
        # overlay means the path is inside the image's writable layer, which
        # --rm deletes on exit. That is the failure this whole check exists for:
        # a run that looks successful and leaves nothing behind.
        is_bind = mount["fstype"] not in ("overlay",)
        report.add("artifacts", "mount", PASS if is_bind else FAIL,
                   f"{mount['mount_point']} is {mount['fstype']} from {mount['source']}"
                   + ("" if is_bind else "  <-- container-internal, wiped on exit"),
                   "" if is_bind else
                   "Artifacts are being written into the container's own filesystem.\n"
                   "Everything written here disappears when the container stops.\n"
                   "Mount a host folder over it:\n"
                   f"  docker run -v /path/on/host:{artifacts.as_posix()} ...\n"
                   "run_docker.sh does this via ARTIFACTS_DIR.",
                   data=mount)

    marker = artifacts / "preflight" / "WROTE_FROM_CONTAINER.txt"

    def _write():
        marker.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        marker.write_text(
            f"Written by app.preflight at {stamp}\n"
            f"hostname={socket.gethostname()}\n"
            f"in_container={in_container()}\n"
            "If you can open this file in your normal file browser, the output\n"
            "path is wired correctly and results survive the container exiting.\n",
            encoding="utf-8")
        # Read it back through a fresh handle. A write that is buffered, or a
        # filesystem that silently discards, both pass a bare write() call.
        assert marker.read_text(encoding="utf-8").startswith("Written by")
        size = marker.stat().st_size
        return report.add("artifacts", "write and read back", PASS,
                          f"{marker.as_posix()} ({size} bytes)")

    guard(report, "artifacts", "write and read back",
          "The mount is read-only, or the container user cannot write to it.\n"
          "On Linux hosts try adding:  --user $(id -u):$(id -g)")(_write)

    def _speed():
        # Small-write throughput, because that is what a TFRecord build is, and
        # because a Windows mount seen through WSL is dramatically slower at it.
        # Worth measuring rather than assuming: it decides whether a build takes
        # two hours or six.
        probe = artifacts / "preflight" / ".speed-probe"
        payload = b"x" * 65536
        start = time.time()
        with probe.open("wb") as handle:
            for _ in range(160):  # ~10 MB in 64 KB writes
                handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        elapsed = time.time() - start
        probe.unlink(missing_ok=True)
        rate = (160 * 65536) / (1024 * 1024) / max(elapsed, 1e-6)
        slow = rate < 20
        return report.add("artifacts", "write speed", WARN if slow else PASS,
                          f"{rate:.0f} MB/s on 64 KB writes",
                          "This is slow for a dataset build -- typical of a Windows\n"
                          "folder mounted into WSL. Point ARTIFACTS_DIR at a native\n"
                          "Linux path for a large build; it often halves the time."
                          if slow else "")

    guard(report, "artifacts", "write speed", "")(_speed)
    return artifacts


# --------------------------------------------------------------------------
# 6. End to end -- MySQL through the real feature functions
# --------------------------------------------------------------------------

def check_pipeline(report: Report, table: str, timeframe: str, artifacts: Path | None) -> None:
    report.section("6. End-to-end: MySQL -> bars -> features")

    def _run():
        import numpy as np

        from .contextual_tfrecord_builder import load_company_context
        from .tactical_features import (
            horizon_for, multi_channel_gaf, pattern_flag, series_indicators,
            slice_indicators, tactical_features, window_sequence,
        )
        from .tfrecord_builder import load_ohlcv, resample_ohlcv

        window_size = 60

        started = time.time()
        raw = load_ohlcv(table)
        report.add("pipeline", "load_ohlcv", PASS,
                   f"{table}: {len(raw):,} rows, "
                   f"{raw['timestamp'].min()} .. {raw['timestamp'].max()} "
                   f"({time.time() - started:.1f}s)",
                   data={"rows": int(len(raw))})

        bars = resample_ohlcv(raw, timeframe)
        if len(bars) < window_size:
            report.add("pipeline", f"resample {timeframe}", FAIL,
                       f"only {len(bars)} complete bars, need {window_size}",
                       "Not a wiring problem -- this table has too little history at\n"
                       "this timeframe. Try a finer --timeframe, or another --table.")
            return
        report.add("pipeline", f"resample {timeframe}", PASS,
                   f"{len(bars):,} complete bars, last at {bars['timestamp'].iloc[-1]}")

        # These are the builder's own functions, imported not reimplemented.
        # If this block runs, the exact code path that produced the training
        # data works on this machine.
        window = bars.iloc[-window_size:]
        indicators = slice_indicators(series_indicators(bars),
                                      len(bars) - window_size, len(bars))
        image = np.transpose(multi_channel_gaf(window, indicators=indicators), (1, 2, 0))
        sequence = window_sequence(window)
        tactical = tactical_features(window, None, timeframe != "1d", indicators=indicators)
        pattern = pattern_flag(window, indicators=indicators)

        shapes = {"image": list(image.shape), "sequence": list(sequence.shape),
                  "tactical": list(tactical.shape), "pattern": int(pattern.flag),
                  "horizon": int(horizon_for(timeframe))}
        finite = all(np.isfinite(array).all() for array in (image, sequence, tactical))
        report.add("pipeline", "feature functions", PASS if finite else FAIL,
                   json.dumps(shapes) + ("" if finite else "  <-- contains NaN or inf"),
                   "" if finite else
                   "Features contain non-finite values. That is a data problem, not a\n"
                   "wiring problem -- inspect the source rows for gaps or zero prices.",
                   data=shapes)

        symbol = table.replace("_MINUTE", "").replace("_minute", "")

        def _context():
            context = load_company_context(symbol)
            return report.add("pipeline", "company context", PASS,
                              f"{symbol}: symbol_id={context.symbol_id} "
                              f"sector_id={context.sector_id} "
                              f"industry_id={context.industry_id}")

        guard(report, "pipeline", "company context",
              "Bars loaded but the company metadata lookup failed. The reference\n"
              "tables (companies / sectors / index membership) are probably absent\n"
              "from this database, even though the price tables are present.")(_context)

        if artifacts is not None:
            sample = artifacts / "preflight" / f"sample-{table}-{timeframe}.npz"
            np.savez_compressed(sample, image=image, sequence=sequence, tactical=tactical)
            report.add("pipeline", "sample artifact", PASS,
                       f"{sample.as_posix()} ({sample.stat().st_size:,} bytes)")

    guard(report, "pipeline", "end to end",
          "The pipeline failed after the connection succeeded. Read the traceback\n"
          "in the JSON report -- this is usually a schema difference in the table.")(_run)


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that Branch A's data, path and output wiring works on this machine.")
    parser.add_argument("--artifacts", type=Path,
                        default=Path(os.environ.get("BRANCH_A_ARTIFACTS", "artifacts")),
                        help="Output folder; should be a host bind mount (default: artifacts)")
    parser.add_argument("--table", default=os.environ.get("BRANCH_A_PREFLIGHT_TABLE", ""),
                        help="MySQL price table to run end-to-end, e.g. AXISBANK")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Treat a missing GPU as a failure rather than a warning")
    parser.add_argument("--json-only", action="store_true",
                        help="Suppress the human report; print JSON to stdout")
    args = parser.parse_args()

    report = Report(quiet=args.json_only)
    if not args.json_only:
        print("=" * 68)
        print("Branch A preflight")
        print(datetime.now(timezone.utc).isoformat(timespec="seconds"), "UTC")
        print("=" * 68)

    check_runtime(report)
    check_imports(report)
    check_gpu(report, args.require_gpu)
    connection = check_mysql(report)
    if connection is not None:
        connection.close()
    artifacts = check_artifacts(report, args.artifacts)

    if not args.table:
        report.section("6. End-to-end: MySQL -> bars -> features")
        report.add("pipeline", "end to end", SKIP,
                   "no --table given",
                   "Pass a real price table to test the full path, e.g.\n"
                   "  --table AXISBANK --timeframe 15m")
    elif connection is None and report.count(FAIL):
        report.section("6. End-to-end: MySQL -> bars -> features")
        report.add("pipeline", "end to end", SKIP, "MySQL is not reachable")
    else:
        check_pipeline(report, args.table, args.timeframe, artifacts)

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "in_container": in_container(),
        "elapsed_seconds": round(time.time() - report.started, 1),
        "summary": {status: report.count(status) for status in (PASS, WARN, FAIL, SKIP)},
        "ok": report.ok,
        "checks": report.checks,
    }

    # Written last, and written to the artifacts folder on purpose: the report
    # is itself a test of the output path. If you can open this file on the host,
    # the mount works.
    if artifacts is not None:
        destination = artifacts / "preflight" / "preflight-report.json"
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            if not args.json_only:
                print(f"\nreport written to {destination.as_posix()}")
        except OSError as error:
            if not args.json_only:
                print(f"\ncould not write report: {error}", file=sys.stderr)

    if args.json_only:
        print(json.dumps(payload, indent=2, default=str))
    else:
        summary = payload["summary"]
        print("\n" + "=" * 68)
        print(f"{summary[PASS]} passed, {summary[WARN]} warnings, "
              f"{summary[FAIL]} failed, {summary[SKIP]} skipped "
              f"in {payload['elapsed_seconds']}s")
        if report.ok:
            print("Wiring is good. Data link, path link and output path all work.")
        else:
            print("FAILURES -- fix the '->' suggestions above before running a build.")
        print("=" * 68)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
