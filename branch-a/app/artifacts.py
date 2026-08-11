"""Locate the artifacts folder, on either side of the WSL boundary.

THE SITUATION

`branch-a/artifacts` on this project is NOT a directory and must not be turned
into one. It is a symlink created inside WSL pointing at
`/home/aryant/branch-a-artifacts`. That is deliberate: artifacts live on the
native Linux filesystem rather than on NTFS through a mount, and the difference
is the single largest speedup available to a dataset build. run_docker.sh says
so and its preflight measures it. Docker mounts the same folder. Replacing the
link with a real Windows directory would split the Linux and Windows halves of
this project in two, silently, with nothing appearing to go wrong until results
went missing.

WSL creates that link with the reparse tag IO_REPARSE_TAG_LX_SYMLINK
(0xA000001D). Windows understands the tag well enough to list the entry but not
to follow it, so from Windows Python:

    artifacts.exists()     -> True
    artifacts.is_dir()     -> False
    artifacts.is_file()    -> True     (Archive, ReparsePoint, Length 0)
    artifacts.is_symlink() -> False    (Python only recognises the NTFS tags)

`mkdir(parents=True, exist_ok=True)` therefore raises WinError 183 -- exist_ok
forgives an existing DIRECTORY and nothing else -- with a message that mentions
neither WSL nor symlinks.

WHAT THIS MODULE DOES INSTEAD

It follows the link itself. The reparse buffer holds the Linux target as UTF-8,
readable with one DeviceIoControl call, and Windows can reach that same
directory through the WSL file server at
`\\wsl.localhost\<distro>\home\aryant\branch-a-artifacts`. So a Windows process
and a WSL process end up reading and writing the SAME directory, which is the
whole point of the link.

Nothing here creates, moves, deletes or rewrites the reparse point.

Check what it resolves to at any time:

    python -m app.artifacts
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from .env_config import env_file_values

# Stable, though undocumented in Python: the reparse tags WSL uses.
# os.stat().st_reparse_tag exists on Windows from 3.8 onwards.
IO_REPARSE_TAG_LX_SYMLINK = 0xA000001D
IO_REPARSE_TAG_AF_UNIX = 0x80000023

# How Windows reaches a WSL filesystem. wsl.localhost is the modern spelling;
# wsl$ still works and is all that older builds understand, so both are tried.
UNC_PREFIXES = (r"\\wsl.localhost", r"\\wsl$")


def is_wsl_symlink(path: Path) -> bool:
    """True when Windows can see this entry but cannot follow it.

    Checked by reparse tag, not by inferring from the attributes. An ordinary
    NTFS junction or symlink IS followable and must not be caught here --
    reporting a working path as broken would be worse than the error this
    module exists to remove.
    """
    if os.name != "nt":
        return False
    try:
        tag = getattr(os.stat(path, follow_symlinks=False), "st_reparse_tag", 0)
    except OSError:
        return False
    return tag in (IO_REPARSE_TAG_LX_SYMLINK, IO_REPARSE_TAG_AF_UNIX)


def read_lx_symlink_target(path: Path) -> str | None:
    """The Linux path a WSL symlink points at, read from its reparse buffer.

    Layout for IO_REPARSE_TAG_LX_SYMLINK:

        ULONG  ReparseTag          4 bytes
        USHORT ReparseDataLength   2 bytes
        USHORT Reserved            2 bytes
        ULONG  Version             4 bytes   (== 2)
        CHAR   Target[]                      UTF-8, NOT null-terminated

    So the target occupies bytes 12 .. 8 + ReparseDataLength.

    Done with DeviceIoControl rather than by shelling out to `fsutil
    reparsepoint query` and parsing a hex dump: the hex dump is a human display
    format that has no compatibility promise, and parsing it would break on a
    Windows update for no benefit.
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    FSCTL_GET_REPARSE_POINT = 0x000900A8
    FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    OPEN_EXISTING = 3
    FILE_SHARE_ALL = 0x00000007
    MAX_REPARSE_BUFFER = 16 * 1024
    INVALID_HANDLE = ctypes.c_void_p(-1).value

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.HANDLE]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                         wintypes.LPVOID, wintypes.DWORD,
                                         wintypes.LPVOID, wintypes.DWORD,
                                         ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    kernel32.DeviceIoControl.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    # Zero access rights are enough to query a reparse point, and asking for no
    # more than needed means this still works on a folder the user cannot read.
    # OPEN_REPARSE_POINT is what makes the open return the LINK rather than
    # following it -- without it the call fails, because Windows cannot follow
    # this kind of link at all, which is the entire problem.
    handle = kernel32.CreateFileW(
        str(path), 0, FILE_SHARE_ALL, None, OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, None)
    # A HANDLE restype comes back as an int, or as None for a null handle, so
    # both are checked rather than only the documented sentinel.
    if not handle or handle == INVALID_HANDLE:
        return None
    try:
        buffer = ctypes.create_string_buffer(MAX_REPARSE_BUFFER)
        returned = wintypes.DWORD(0)
        ok = kernel32.DeviceIoControl(
            handle, FSCTL_GET_REPARSE_POINT, None, 0,
            buffer, MAX_REPARSE_BUFFER, ctypes.byref(returned), None)
        if not ok or returned.value < 12:
            return None
        raw = buffer.raw[:returned.value]
        data_length = int.from_bytes(raw[4:6], "little")
        target = raw[12:8 + data_length]
        text = target.decode("utf-8", errors="replace").strip("\x00").strip()
        return text or None
    finally:
        kernel32.CloseHandle(handle)


@lru_cache(maxsize=1)
def wsl_distributions() -> tuple[str, ...]:
    """Installed distribution names, in the order wsl.exe reports them.

    Order matters slightly: the default distribution comes first, so a target
    that exists in more than one distribution resolves to the one the user would
    have got by typing `wsl`.
    """
    if os.name != "nt":
        return ()
    try:
        result = subprocess.run(["wsl.exe", "-l", "-q"], capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        result = None
    names: list[str] = []
    if result is not None and result.returncode == 0:
        # wsl.exe writes UTF-16-LE, not the console code page.
        text = result.stdout.decode("utf-16-le", errors="ignore")
        names = [line.strip().strip("\x00") for line in text.splitlines() if line.strip()]
    if not names:
        # wsl.exe may be absent from PATH in some shells even where WSL works.
        # The file server root is enumerable, so ask it directly.
        for prefix in UNC_PREFIXES:
            try:
                names = [entry.name for entry in Path(prefix).iterdir()]
            except OSError:
                continue
            if names:
                break
    return tuple(names)


@lru_cache(maxsize=8)
def unc_for_linux_path(linux_path: str) -> str | None:
    """`/home/aryant/x` -> `\\\\wsl.localhost\\Ubuntu\\home\\aryant\\x`.

    Every distribution is tried and the candidate is CHECKED rather than
    assumed, because a path that exists in one distribution says nothing about
    another, and returning an unverified UNC would only move the failure later.
    """
    if os.name != "nt" or not linux_path.startswith("/"):
        return None
    tail = linux_path.strip("/").replace("/", "\\")
    for distro in wsl_distributions():
        for prefix in UNC_PREFIXES:
            candidate = f"{prefix}\\{distro}\\{tail}"
            try:
                if Path(candidate).is_dir():
                    return candidate
            except OSError:
                continue
    return None


def resolve_wsl_link(path: Path) -> Path | None:
    """A Windows-traversable path for a WSL symlink, or None.

    None covers several distinct situations -- not a link, WSL not installed,
    the distribution stopped, the target missing -- and the caller is expected
    to fall back rather than fail, since on Linux and inside the container the
    original path is correct as it stands.
    """
    if not is_wsl_symlink(path):
        return None
    target = read_lx_symlink_target(path)
    if not target:
        return None
    unc = unc_for_linux_path(target)
    return Path(unc) if unc else None


def env_file_setting(name: str = "ARTIFACTS_DIR") -> str | None:
    """One setting from branch-a/.env.

    The parsing lives in env_config, which owns the file. Two parsers for one
    configuration file is how the artifacts folder ended up meaning different
    things in different processes, and repeating that here to save an import
    would be a poor trade.
    """
    return env_file_values().get(name)


def artifacts_root(explicit: Path | None = None) -> Path:
    """Where artifacts live, as a path THIS process can actually use.

    Order of precedence:

      1. an explicit path passed on the command line
      2. BRANCH_A_ARTIFACTS -- set by the Dockerfile, so it wins inside the
         container and names the mount rather than the host folder
      3. ARTIFACTS_DIR in the environment, the same variable run_docker.sh and
         run_docker.ps1 accept
      4. ARTIFACTS_DIR in branch-a/.env, so a native run lands where the Docker
         runs land without anyone having to remember a second setting
      5. ./artifacts -- and if that is a WSL symlink, the same directory reached
         through the WSL file server instead

    Step 5 is why this module exists at first: `./artifacts` is NOT assumed to
    be a Windows-traversable directory, and when it is a link it is followed, so
    a Windows process and a WSL process agree on which directory they mean.

    Nothing here creates anything, so a caller that only reads can do so even
    when the destination could not be written to.
    """
    if explicit is not None:
        return Path(explicit)
    for variable in ("BRANCH_A_ARTIFACTS", "ARTIFACTS_DIR"):
        configured = os.environ.get(variable)
        if configured:
            return Path(configured)
    from_file = env_file_setting()
    if from_file:
        return Path(from_file)
    default = Path("artifacts")
    return resolve_wsl_link(default) or default


def describe_obstruction(path: Path) -> str:
    """Why `path` cannot be used as a directory, in terms that suggest a fix."""
    if is_wsl_symlink(path):
        target = read_lx_symlink_target(path) or "(target unreadable)"
        distros = wsl_distributions()
        found = ", ".join(distros) if distros else "none detected"
        return (
            f"{path} is a WSL symlink to {target}.\n"
            f"  Windows can see it but cannot follow it directly, and this "
            f"process could not reach\n"
            f"  that target through the WSL file server either.\n"
            f"\n"
            f"  WSL distributions found: {found}\n"
            f"\n"
            f"  Most likely the distribution is stopped. Start it and retry:\n"
            f"      wsl -d <distro> -e true\n"
            f"\n"
            f"  Or name the folder explicitly, by its UNC path:\n"
            f"      $env:BRANCH_A_ARTIFACTS = "
            f"'\\\\wsl.localhost\\<distro>{target.replace('/', chr(92))}'\n"
            f"\n"
            f"  Or run inside WSL, where the link resolves natively:\n"
            f"      wsl -e bash -lc 'cd <repo>/branch-a && python3 -m app.<module>'\n"
            f"\n"
            f"  The symlink is intentional. Do not replace it with a real directory."
        )
    if path.exists():
        return (f"{path} exists but is not a directory. Move or rename it, or set "
                f"BRANCH_A_ARTIFACTS / --output to somewhere else.")
    return f"{path} could not be created."


def ensure_directory(path: Path) -> Path:
    """Make `path` usable as a directory, or explain precisely why it is not.

    Checks BEFORE creating. `mkdir(exist_ok=True)` forgives an existing
    directory and nothing else, so on a reparse point it raises an error whose
    text names neither the reparse point nor WSL.
    """
    if path.is_dir():
        return path
    if path.exists() or is_wsl_symlink(path):
        raise NotADirectoryError(describe_obstruction(path))
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        # A PARENT may be the obstruction rather than the leaf -- for instance
        # artifacts/<experiment>/models, where `artifacts` itself is the link.
        for parent in path.parents:
            if is_wsl_symlink(parent) or (parent.exists() and not parent.is_dir()):
                raise NotADirectoryError(describe_obstruction(parent)) from error
        raise
    return path


def writable_output(default_name: str, explicit: Path | None = None,
                    subdirectory: str = "") -> Path:
    """Full path for one output file, with its directory guaranteed to exist.

    `explicit` wins outright and is created wherever it points, so a single file
    can always be redirected with --output without having to fix the whole
    environment first.
    """
    if explicit is not None:
        target = Path(explicit)
        ensure_directory(target.parent if str(target.parent) else Path("."))
        return target
    root = artifacts_root()
    directory = root / subdirectory if subdirectory else root
    ensure_directory(directory)
    return directory / default_name


def readable_directory(path: Path) -> bool:
    """Whether a directory can actually be listed from here.

    `exists()` is not enough on Windows: a WSL symlink exists, reports itself as
    a file, and then yields nothing when globbed -- so a caller testing exists()
    sees success followed by an empty result, and blames the wrong thing.
    """
    return path.is_dir()


def main() -> int:
    """Report what this resolves to, so it can be checked without a training run."""
    print(f"platform            : {sys.platform} (os.name={os.name})")
    print(f"cwd                 : {Path.cwd()}")

    default = Path("artifacts")
    print(f"\n./artifacts exists  : {default.exists()}")
    print(f"./artifacts is_dir  : {default.is_dir()}")
    print(f"./artifacts WSL link: {is_wsl_symlink(default)}")
    if is_wsl_symlink(default):
        print(f"  link target       : {read_lx_symlink_target(default)}")
        print(f"  distributions     : {', '.join(wsl_distributions()) or 'none detected'}")
        resolved = resolve_wsl_link(default)
        print(f"  resolved to       : {resolved or 'COULD NOT RESOLVE'}")

    # Every source is printed, not just the winner. Two artifact roots on one
    # machine is the failure this whole module is guarding against, and it is
    # invisible unless the losing candidates are shown too.
    print(f"\nBRANCH_A_ARTIFACTS  : {os.environ.get('BRANCH_A_ARTIFACTS') or '(unset)'}")
    print(f"ARTIFACTS_DIR (env) : {os.environ.get('ARTIFACTS_DIR') or '(unset)'}")
    print(f"ARTIFACTS_DIR (.env): {env_file_setting() or '(unset)'}")

    # Key NAMES only. This file holds the MySQL password, and a diagnostic that
    # prints it is a diagnostic nobody can paste into a chat window.
    from .env_config import ENV_PATH, env_file_values
    keys = sorted(key for key in env_file_values() if key.startswith("BRANCH_A_"))
    print(f"\n.env                : {ENV_PATH}  ({'found' if ENV_PATH.exists() else 'MISSING'})")
    print(f"  defines           : {', '.join(keys) or '(no BRANCH_A_* settings)'}")

    root = artifacts_root()
    print(f"\nartifacts_root()    : {root}")
    print(f"  usable as a dir   : {root.is_dir()}")
    if not root.is_dir():
        print(f"\n{describe_obstruction(root)}")
        return 1
    try:
        entries = sorted(entry.name for entry in root.iterdir())[:10]
        print(f"  contains          : {', '.join(entries) or '(empty)'}")
    except OSError as error:
        print(f"  could not list    : {error}")
        return 1

    # The other root, if there is one. Experiments split across two folders is
    # not an error the code can resolve on its own -- both are real, and which
    # one is wanted depends on which run produced it -- so it is reported rather
    # than silently merged or silently ignored.
    other = resolve_wsl_link(Path("artifacts")) or Path("artifacts")
    if other.is_dir() and other.resolve() != root.resolve():
        try:
            spare = sorted(entry.name for entry in other.iterdir())[:10]
        except OSError:
            spare = []
        print(f"\nNOTE: ./artifacts resolves to a DIFFERENT folder that also has data:")
        print(f"  {other}")
        print(f"  contains          : {', '.join(spare) or '(empty)'}")
        print(f"  Experiments are split across two roots. Pass --models-dir or "
              f"--data-dir explicitly\n  when reading from the one that is not "
              f"selected above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
