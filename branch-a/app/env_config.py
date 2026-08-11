"""Read branch-a/.env the way the launchers read it.

WHY THIS EXISTS

`.env` is consumed by run_docker.sh and run_docker.ps1. They read it, pass the
values to `docker run -e`, and the container sees BRANCH_A_MYSQL_HOST and the
rest as ordinary environment variables. Everything inside the image therefore
works without knowing that a .env file was ever involved.

Running the same modules NATIVELY skips that entirely. The scan and the results
collector need no GPU, so running them directly is the sensible thing to do --
and directly is exactly the path where nothing has ever loaded .env. The result
is a module that works in Docker and fails on the host with

    RuntimeError: missing MySQL configuration: BRANCH_A_MYSQL_HOST, ...

while a file containing precisely that setting sits next to it. The same gap
put the artifacts folder in two different places on this machine: Docker runs
followed ARTIFACTS_DIR from .env, native runs followed ./artifacts, and neither
knew about the other.

So the fix is not to copy settings into a second place. It is for the native
path to read the one file that already holds them.

PRECEDENCE

Anything already exported in the shell WINS over the file, matching
run_docker.sh exactly:

    BRANCH_A_MYSQL_HOST=1.2.3.4 python -m app.liquidity_scan

must use 1.2.3.4 and not be silently overridden. A one-off override that gets
ignored is worse than no override at all, because the command appears to have
worked.

PARSING

KEY=VALUE lines whose key is a valid shell identifier, with one optional layer
of surrounding quotes stripped. Everything else is skipped rather than
evaluated. A .env is a configuration file, not a script, and treating it as one
is how a stray line becomes a command.

SECRETS

This file holds the MySQL password. Values are never printed, logged or
returned by the reporting helpers -- only key names are.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

# Located relative to THIS FILE, not the working directory, so it resolves the
# same however a module was invoked -- `python -m app.x` from branch-a, from the
# repository root, or from anywhere else.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

ASSIGNMENT = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


@lru_cache(maxsize=1)
def env_file_values(path: str = "") -> dict[str, str]:
    """Every setting in .env, as a plain dictionary.

    Later assignments overwrite earlier ones, matching shell behaviour: the
    shipped file has ARTIFACTS_DIR commented out twice above the live line, and
    a first-wins reading would pick up the wrong one the moment a comment marker
    moved.
    """
    target = Path(path) if path else ENV_PATH
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    values: dict[str, str] = {}
    for line in text.splitlines():
        match = ASSIGNMENT.match(line)
        if not match:
            continue
        key, raw = match.group(1), match.group(2).strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
            raw = raw[1:-1]
        if raw:
            values[key] = raw
    return values


def apply_env_file(prefixes: tuple[str, ...] = ("BRANCH_A_", "ARTIFACTS_DIR")) -> list[str]:
    """Fill in settings the shell did not already provide. Returns key NAMES.

    Restricted to this project's own prefixes rather than importing the file
    wholesale. A .env can accumulate anything over time, and quietly exporting
    unrelated keys into the process environment is a side effect nobody asked
    for -- particularly for a file that also holds a database password.

    Never overwrites an existing variable, so an explicit
    `$env:BRANCH_A_MYSQL_HOST = ...` in the shell still wins.
    """
    applied: list[str] = []
    for key, value in env_file_values().items():
        if not key.startswith(prefixes):
            continue
        if os.environ.get(key):
            continue
        os.environ[key] = value
        applied.append(key)
    return applied


def describe_source(names: list[str]) -> str:
    """One line naming which settings came from the file. Names only, no values."""
    if not names:
        return ""
    return (f"loaded {len(names)} setting(s) from {ENV_PATH.name}: "
            f"{', '.join(sorted(names))}")


# Names that mean "the machine hosting this container". They are resolvable
# ONLY from inside a container; on the host itself they are either unresolvable
# or, with Docker Desktop, resolvable to an address with nothing listening --
# which is worse, because it fails as a refused connection rather than as an
# unknown name, and refused connections read like "the database is down".
DOCKER_HOST_ALIASES = {"host.docker.internal", "gateway.docker.internal"}


def in_container() -> bool:
    """Whether this process is inside the Branch A container."""
    return Path("/.dockerenv").exists()


def default_gateway() -> str | None:
    """The gateway address from the kernel routing table, on Linux.

    Inside WSL, `localhost` is the WSL VM, not Windows -- so a MySQL running on
    the Windows host is reached at the default gateway instead. Read from
    /proc/net/route rather than by shelling out to `ip`, which is not installed
    on every image.

    The Destination and Gateway columns are little-endian hex, so 0100A8C0 is
    192.168.0.1 read backwards.
    """
    try:
        lines = Path("/proc/net/route").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines[1:]:
        fields = line.split()
        if len(fields) < 3 or fields[1] != "00000000":
            continue
        try:
            packed = int(fields[2], 16)
        except ValueError:
            continue
        return ".".join(str((packed >> shift) & 0xFF) for shift in (0, 8, 16, 24))
    return None


@lru_cache(maxsize=1)
def database_host() -> tuple[str, str]:
    """The address to actually dial, plus a note explaining any substitution.

    BRANCH_A_MYSQL_HOST in .env is written for the container, because that is
    what run_docker passes through and what the image needs. Running the same
    module natively inherits a name that only means something one layer down.

    Rather than keep a second copy of the setting for native runs -- which is
    how this project ended up with two artifact folders -- the alias is
    translated for the context actually in force:

        in a container     -> unchanged; the alias is correct there
        on Windows         -> 127.0.0.1; the host IS this machine
        in WSL             -> the default gateway; localhost is the WSL VM,
                              not Windows, so a MySQL on Windows is not there

    The substitution is REPORTED rather than done silently. Quietly redirecting
    a database connection is the kind of help that costs an hour the first time
    it is wrong.
    """
    configured = os.environ.get("BRANCH_A_MYSQL_HOST", "")
    if configured.lower() not in DOCKER_HOST_ALIASES or in_container():
        return configured, ""

    if os.name == "nt":
        return "127.0.0.1", (
            f"{configured} is a container-only name; this process is on the host, "
            f"so connecting to 127.0.0.1 instead.\n"
            f"  Override with:  $env:BRANCH_A_MYSQL_HOST = '...'")

    gateway = default_gateway()
    if gateway:
        return gateway, (
            f"{configured} is a container-only name; this process is in WSL, "
            f"so connecting to the default gateway {gateway} instead "
            f"(localhost here is the WSL VM, not Windows).\n"
            f"  Override with:  BRANCH_A_MYSQL_HOST=... python -m app.<module>")
    return "127.0.0.1", (
        f"{configured} is a container-only name and no default gateway was "
        f"found; falling back to 127.0.0.1.")


def require(*names: str) -> None:
    """Fail with a message that says where the setting was looked for.

    "missing MySQL configuration: BRANCH_A_MYSQL_HOST" is true but unhelpful
    when a file containing BRANCH_A_MYSQL_HOST is sitting beside the module. The
    message below names the file, says whether it was found, and lists which of
    the required keys it actually defines.
    """
    missing = [name for name in names if not os.environ.get(name)]
    if not missing:
        return

    present = env_file_values()
    if not ENV_PATH.exists():
        detail = (f"{ENV_PATH} does not exist.\n"
                  f"  Copy the template and fill it in:\n"
                  f"      copy .env.example .env")
    else:
        defined = [name for name in missing if name in present]
        if defined:
            detail = (f"{ENV_PATH} defines {', '.join(defined)}, but the value is "
                      f"empty or commented out.\n"
                      f"  Check for a leading '#' or a blank right-hand side.")
        else:
            detail = (f"{ENV_PATH} exists but does not define "
                      f"{', '.join(missing)}.\n"
                      f"  Add them there, or set them for this session:\n"
                      + "\n".join(f"      $env:{name} = '...'" for name in missing))

    raise RuntimeError(f"missing configuration: {', '.join(missing)}\n  {detail}")
