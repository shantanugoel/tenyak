#!/usr/bin/env python3
"""The host quiet window: one turn lock and one quiet lock, shared by
`tools/quiet`, `tools/gpu` and `tools/gate`.

Why: several agents build and test on this box at once, and a timing taken
beside another process's compiler is worthless (issue #150).  `tools/gpu`
serialises GPU *time*; this serialises heavy *host* work against the
measurements that need it.

    tmp/gpu.quiet.turn.lock   exclusive, held only while a waiter asks for the
                              quiet lock, so a waiting writer keeps new arrivals
                              out and a waiting reader keeps its place
    tmp/gpu.quiet.lock        shared for host work (builds, CPU tests, clippy),
                              exclusive for a measurement window

Both live next to the fully resolved `tmp/gpu.lock`, so a linked worktree that
links its GPU locks to the main checkout shares the machine's quiet window
without a fourth link.  Everything is advisory flock: it only works because
every agent wraps its own heavy jobs in `tools/quiet` and runs its benchmarks
through `tools/gpu`.

Protocol limits, by design: no nested lease (a wrapper inside a wrapper
deadlocks, and the entry checks refuse it), no GPU-dependent wait while holding
host access, no daemon or idle shell under `tools/quiet` (the lock lives as
long as the last copy of the descriptor, a detached child included), and wrap
the actual foreground job.
"""

import contextlib
import errno
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = HERE

# the GPU lease files `tools/gpu` takes, in its own order
GPU_LOCKS = ("gpu.lock", "gpu.bench.lock", "gpu.mem.lock")
TURN_NAME = "gpu.quiet.turn.lock"
QUIET_NAME = "gpu.quiet.lock"
LOCK_FILES = {"turn": TURN_NAME, "quiet": QUIET_NAME, "gpu": GPU_LOCKS[0], "bench": GPU_LOCKS[1], "mem": GPU_LOCKS[2]}
ALL_KINDS = ("turn", "quiet", "gpu", "bench", "mem")

WRAPPERS = ("quiet", "gpu", "gate")
SHELLS = ("bash", "sh", "dash", "zsh", "ksh")

WRITER_TIMEOUT = 600.0  # s: a measurement window waits this long for the host to drain
READER_TIMEOUT = 3600.0  # s: a build waits this long for a window
POLL = 0.05  # s between attempts; the cost of polling instead of a waiter child

_OWN_FDS = set()  # descriptors this process opened for a lock (not inherited ones)
_HELD = []  # (mode, fd) of the quiet locks this process holds
_GUARD = threading.Lock()
_GIT_CACHE = {}


class QuietLockError(Exception):
    """Admission failed: nothing ran unprotected."""


# ---- paths ---------------------------------------------------------------
def _git(args, root):
    """`git -C root` with any inherited Git directory override dropped, so the answer
    is always about `root` and never about the caller's own checkout."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, env=env)


def git_layout(root=ROOT):
    """(linked_worktree, main_root) for `root`.  Fails closed on ambiguous metadata."""
    if root in _GIT_CACHE:
        return _GIT_CACHE[root]
    git_dir = _git(["rev-parse", "--path-format=absolute", "--git-dir"], root)
    common = _git(["rev-parse", "--path-format=absolute", "--git-common-dir"], root)
    if git_dir.returncode or common.returncode or not git_dir.stdout.strip() or not common.stdout.strip():
        raise QuietLockError(f"{root} has no usable git metadata (git rev-parse failed); refusing to guess "
                             "which checkout owns the machine's locks")
    listing = _git(["worktree", "list", "--porcelain", "-z"], root)
    first = listing.stdout.split("\0")[0].strip() if listing.returncode == 0 else ""
    if not first.startswith("worktree "):
        raise QuietLockError(f"{root} has no usable worktree list (git worktree list failed); refusing to guess "
                             "which checkout owns the machine's locks")
    main = os.path.realpath(first[len("worktree "):])
    linked = os.path.isfile(os.path.join(root, ".git")) or \
        os.path.realpath(git_dir.stdout.strip()) != os.path.realpath(common.stdout.strip())
    _GIT_CACHE[root] = (linked, main)
    return _GIT_CACHE[root]


def lock_dir(root=ROOT):
    """Where the turn and quiet locks live: the parent of the fully resolved `tmp/gpu.lock`."""
    return os.path.dirname(os.path.realpath(os.path.join(root, "tmp", GPU_LOCKS[0])))


def lock_path(kind, root=ROOT):
    return os.path.join(lock_dir(root), LOCK_FILES[kind]) if kind in ("turn", "quiet") \
        else os.path.join(root, "tmp", LOCK_FILES[kind])


def _link_help(link, want, why, main):
    name = os.path.basename(want)
    return (f"{link} is {why}; it must be a symlink to {want}\n"
            f"  a linked worktree keeps a real tmp/ and links only the GPU locks to the main checkout:\n"
            f"    mkdir -p tmp && ln -sfn {os.path.join(main, 'tmp', name)} tmp/{name}\n"
            f"  (never repair or replace a lock another process may be holding)")


def check_paths(gpu=False, root=ROOT):
    """Validate this checkout's `tmp/` and GPU lock links before anything is created.

    A linked worktree must keep a real `tmp/` and link its GPU lock files to the
    main checkout's, so every tree on the machine takes the same leases.  A
    regular file left behind by an earlier run, a linked `tmp/`, a local target,
    a loop or an unrelated destination are all refused: a quiet window that only
    half the trees can see is worse than none.
    """
    linked, main = git_layout(root)
    if not linked:
        return lock_dir(root)
    tmp = os.path.join(root, "tmp")
    if os.path.islink(tmp):
        raise QuietLockError(f"{tmp} is a symlink: a linked worktree needs a real tmp/ "
                             f"(only {', '.join('tmp/' + n for n in GPU_LOCKS)} may be links)")
    if not os.path.isdir(tmp):
        raise QuietLockError(f"{tmp} is missing: create a real tmp/ in this worktree "
                             f"and link {' '.join(GPU_LOCKS)} into it")
    own = os.path.realpath(tmp)
    for name in (GPU_LOCKS if gpu else GPU_LOCKS[:1]):
        link = os.path.join(tmp, name)
        want = os.path.realpath(os.path.join(main, "tmp", name))
        if not os.path.lexists(link):
            raise QuietLockError(_link_help(link, want, "missing", main))
        if not os.path.islink(link):
            raise QuietLockError(_link_help(link, want, "a regular file, not a link", main))
        try:
            os.stat(link)  # a loop, or a target we may not inspect
        except FileNotFoundError:
            pass  # permitted: the main checkout creates the final file on first use
        except OSError as x:
            raise QuietLockError(_link_help(link, want, f"unresolvable ({x.strerror or x})", main))
        target = os.path.realpath(link)
        if os.path.commonpath([target, own]) == own:
            raise QuietLockError(_link_help(link, want, f"a link to this worktree's own {target}", main))
        if os.path.basename(target) != name:
            raise QuietLockError(_link_help(link, want, f"a link to the wrong file {target}", main))
        if target != want:
            raise QuietLockError(_link_help(link, want, f"a link to an unrelated {target}", main))
    return lock_dir(root)


# ---- descriptors ---------------------------------------------------------
def open_fds():
    """[(fd, stat)] for every numeric `/proc/self/fd` entry; a vanished one is skipped."""
    try:
        names = os.listdir("/proc/self/fd")
    except OSError as x:
        raise QuietLockError(f"cannot list /proc/self/fd ({x.strerror or x}); refusing to guess what is inherited")
    out = []
    for name in names:
        if not name.isdigit():
            continue
        try:
            out.append((int(name), os.fstat(int(name))))
        except FileNotFoundError:
            continue  # the listing's own descriptor, or a race
        except OSError as x:
            if x.errno == errno.EBADF:
                continue  # closed between the listing and the stat
            raise QuietLockError(f"cannot inspect fd {name} ({x.strerror or x}); refusing to guess what is inherited")
    return out


def _ids(kinds, root):
    ids = {}
    for kind in kinds:
        path = lock_path(kind, root)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            continue  # absent until first use
        except OSError as x:
            raise QuietLockError(f"cannot inspect {path} ({x.strerror or x}); refusing to guess what is inherited")
        ids[(st.st_dev, st.st_ino)] = kind
    return ids


def inherited_locks(kinds=ALL_KINDS, root=ROOT):
    """[(kind, fd)] for descriptors this process inherited that hold one of `kinds`."""
    ids = _ids(kinds, root)
    if not ids:
        return []
    with _GUARD:  # one snapshot of the descriptors and of the ones we opened ourselves
        return [(ids[(st.st_dev, st.st_ino)], fd) for fd, st in open_fds()
                if fd not in _OWN_FDS and (st.st_dev, st.st_ino) in ids]


def held_fd(kind, root=ROOT):
    """An open descriptor holding `kind`'s lock file, whatever its number, or None."""
    ids = _ids((kind,), root)
    if not ids:
        return None
    for fd, st in open_fds():
        if (st.st_dev, st.st_ino) in ids:
            return fd
    return None


def reject_inherited(kinds, who, root=ROOT):
    found = inherited_locks(kinds, root)
    if found:
        raise QuietLockError(f"{who} inherited a held {'/'.join(sorted({k for k, _ in found}))} lock "
                             f"(fd {', '.join(str(fd) for _, fd in sorted(found, key=lambda t: t[0]))}): "
                             "a lease inside a lease deadlocks -- run the job directly, or unwrap the outer one")


# ---- direct nesting ------------------------------------------------------
def _program(cmd0, path_env):
    """`cmd0` as a real path: as given when it has a separator, else from PATH."""
    if not cmd0:
        return None
    if os.path.sep in cmd0:
        return os.path.realpath(cmd0)
    for d in (path_env or "").split(os.pathsep):
        p = os.path.join(d or ".", cmd0)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return os.path.realpath(p)
    return None


def _wrapper(path):
    """Which `tools/<name>` script `path` is (any checkout's, or this one's by identity)."""
    if not path:
        return None
    for name in WRAPPERS:
        if os.path.basename(path) == name and os.path.basename(os.path.dirname(path)) == "tools":
            return name
        try:
            if os.path.samefile(path, os.path.join(TOOLS, name)):
                return name
        except OSError:
            pass
    return None


def script_operand(cmd, program):
    """The script a direct Python or Bash invocation runs, or None.  A `-c` string
    is never parsed: only a real script operand is looked at."""
    base = os.path.basename(program or (cmd[0] if cmd else ""))
    python = base.startswith("python")
    if not python and base not in SHELLS:
        return None
    args = cmd[1:]
    for i, a in enumerate(args):
        if a == "--":
            return args[i + 1] if i + 1 < len(args) else None
        if a.startswith("-"):
            if a == "-c" or (not python and "c" in a.lstrip("-")):
                return None  # code, not a file
            if a == "-m" or (python and a in ("-X", "-W")):
                return None  # a module or an option value, not this script
            continue
        return a
    return None


def nested_wrapper(cmd, environ=None, allow_gate=None):
    """The `tools/` wrapper `cmd` directly runs, or None.  `allow_gate` is the
    predicate for the one permitted inner gate; every other gate is nesting."""
    environ = os.environ if environ is None else environ
    if not cmd:
        return None
    program = _program(cmd[0], environ.get("PATH"))
    kind = _wrapper(program) or _wrapper(os.path.realpath(cmd[0]) if os.path.sep in cmd[0] else None)
    if kind is None:
        operand = script_operand(cmd, program)
        if operand:
            kind = _wrapper(os.path.realpath(operand)) or _wrapper(operand)
    if kind == "gate" and allow_gate is not None and allow_gate(cmd, program):
        return None
    return kind


def inner_gate_ok(cmd, program, exclusive, environ=None):
    """`tools/gpu`'s one permitted direct gate: an exclusive run, `TENYAK_GATE_INNER=1`,
    and the Python interpreter running *this* checkout's own `tools/gate`."""
    environ = os.environ if environ is None else environ
    if not exclusive or environ.get("TENYAK_GATE_INNER") != "1":
        return False
    if not program or not os.path.basename(program).startswith("python"):
        return False
    script = script_operand(cmd, program)
    if not script:
        return False
    try:
        return os.path.samefile(script, os.path.join(TOOLS, "gate"))
    except OSError:
        return False


# ---- admission -----------------------------------------------------------
def _open(path):
    """Open a lock file and remember the descriptor as ours.  Opening and recording
    happen under `_GUARD`, so a concurrent `inherited_locks()` can never see a
    descriptor we opened and mistake it for an inherited one."""
    with _GUARD:
        try:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)
            except PermissionError:
                fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError as x:
            raise QuietLockError(f"cannot open {path} ({x.strerror or x})")
        _OWN_FDS.add(fd)
        return fd


def _close(fd):
    with _GUARD:
        _OWN_FDS.discard(fd)
        try:
            os.close(fd)
        except OSError:
            pass


def _flock(fd, how, path, deadline, cancel, t0, what, mode):
    """`how` on `fd`, polling: no waiter child to orphan, and cancellation is
    noticed within one sleep."""
    warned = False
    while True:
        if cancel and cancel():
            raise QuietLockError(f"cancelled after {time.monotonic() - t0:.1f} s waiting for the {mode} "
                                 f"quiet lock ({path})")
        try:
            fcntl.flock(fd, how | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        except OSError as x:
            raise QuietLockError(f"cannot lock {path} ({x.strerror or x})")
        if not warned:
            print(f"[quiet] waiting for the {mode} quiet window ({path})"
                  + (f" for {what}" if what else ""), file=sys.stderr, flush=True)
            warned = True
        now = time.monotonic()
        if now >= deadline:
            raise QuietLockError(f"timed out after {now - t0:.1f} s waiting for the {mode} quiet lock ({path})")
        time.sleep(min(POLL, deadline - now))


class Held:
    """One held quiet lock: an open file description the caller closes."""

    def __init__(self, mode, fd, path, wait_s):
        self.mode, self.fd, self.path, self.wait_s = mode, fd, path, wait_s

    def release(self):
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        with _GUARD:
            _HELD[:] = [h for h in _HELD if h[1] != fd]
        _close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def acquire(mode="shared", *, timeout=None, cancel=None, what=None, root=ROOT):
    """Take the quiet lock for this process: turn (exclusive), then quiet.

    Returns a `Held` the caller closes.  Every failure -- an unusable path, an
    inherited lock, a lock this process already holds in a conflicting mode, a
    timeout, cancellation -- raises `QuietLockError`, so no caller can fall
    through to unprotected work.
    """
    if mode not in ("shared", "exclusive"):
        raise ValueError(f"mode {mode!r}")
    who = what or f"the {mode} quiet lock"
    check_paths(root=root)
    reject_inherited(("turn", "quiet"), who, root)
    with _GUARD:
        for held_mode, _fd in _HELD:
            if held_mode == "exclusive" or mode == "exclusive":
                raise QuietLockError(f"{who}: this process already holds the quiet lock {held_mode}; "
                                     "a nested window would deadlock")
    t0 = time.monotonic()
    if timeout is None:
        timeout = WRITER_TIMEOUT if mode == "exclusive" else READER_TIMEOUT
    deadline = t0 + timeout
    directory = lock_dir(root)
    turn_path, quiet_path = os.path.join(directory, TURN_NAME), os.path.join(directory, QUIET_NAME)
    turn = quiet = None
    try:
        try:
            os.makedirs(directory, exist_ok=True)  # the main checkout's first use
        except OSError as x:
            raise QuietLockError(f"cannot create {directory} ({x.strerror or x})")
        turn = _open(turn_path)
        _flock(turn, fcntl.LOCK_EX, turn_path, deadline, cancel, t0, what, mode)
        quiet = _open(quiet_path)
        _flock(quiet, fcntl.LOCK_SH if mode == "shared" else fcntl.LOCK_EX, quiet_path, deadline, cancel, t0, what, mode)
        if cancel and cancel():
            raise QuietLockError(f"cancelled after {time.monotonic() - t0:.1f} s waiting for the {mode} "
                                 f"quiet lock ({quiet_path})")
    except BaseException:
        for fd in (turn, quiet):
            if fd is not None:
                _close(fd)
        raise
    _close(turn)  # the turn is only ever held while asking for quiet
    with _GUARD:
        _HELD.append((mode, quiet))
    return Held(mode, quiet, quiet_path, time.monotonic() - t0)


@contextlib.contextmanager
def shared(**kw):
    held = acquire("shared", **kw)
    try:
        yield held
    finally:
        held.release()


@contextlib.contextmanager
def exclusive(**kw):
    held = acquire("exclusive", **kw)
    try:
        yield held
    finally:
        held.release()


# ---- exec ----------------------------------------------------------------
def relocate(fd):
    """Duplicate `fd` above the low descriptors, inheritable, so the command cannot
    clobber the held lock by opening fd 3 or 4."""
    for low in (100, 10):
        try:
            new = fcntl.fcntl(fd, fcntl.F_DUPFD, low)
        except OSError as x:
            if x.errno in (errno.EINVAL, errno.EMFILE):
                continue
            raise QuietLockError(f"cannot move the quiet descriptor above fd {low} ({x.strerror or x})")
        os.set_inheritable(new, True)
        return new
    raise QuietLockError("cannot move the quiet descriptor above the low fds (RLIMIT_NOFILE too small?)")


def exec_protected(argv, held):
    """Replace this process with `argv`, keeping the held lock on a high descriptor."""
    new = relocate(held.fd)
    with _GUARD:
        _OWN_FDS.discard(held.fd)
        _OWN_FDS.add(new)
        _HELD[:] = [(mode, new if fd == held.fd else fd) for mode, fd in _HELD]
    os.close(held.fd)  # the duplicate keeps this open file description, and its lock, alive
    held.fd = new
    try:
        os.execvp(argv[0], argv)
    except BaseException:
        with _GUARD:
            _HELD[:] = [h for h in _HELD if h[1] != new]
        _close(new)
        held.fd = None
        raise


def install_handlers():
    """TERM/HUP during admission unwind as SystemExit(128 + signum); an ignored
    signal stays ignored and INT keeps raising KeyboardInterrupt.  A successful
    exec resets the caught ones.

    An inherited SIG_IGN is honoured on purpose: `nohup tools/quiet ...` asks for
    a job that survives a hangup, and a wrapper that overrode it would kill the
    job the caller asked to keep alive.  A caller that needs the signal to
    unwind must therefore reset the disposition itself."""
    prev = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) == signal.SIG_IGN:
            continue
        try:
            prev[sig] = signal.signal(sig, lambda s, f: sys.exit(128 + s))
        except (ValueError, OSError):
            pass
    return prev


def restore_handlers(prev):
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError, TypeError):
            pass


# ---- the gate's entry ----------------------------------------------------
def gate_entry(needs_gpu, environ=None, root=ROOT):
    """`tools/gate`'s entry check, before the lease, the run directory or any lock.

    Turn and quiet are refused on every path (a gate inside a quiet window would
    wait for itself).  The GPU lease descriptors are refused unless this is the
    GPU-requiring inner invocation, which must instead hold them.
    """
    environ = os.environ if environ is None else environ
    check_paths(gpu=needs_gpu, root=root)
    inner = needs_gpu and environ.get("TENYAK_GATE_INNER") == "1"
    reject_inherited(("turn", "quiet") if inner else ALL_KINDS, "gate", root)
    if inner and environ.get("TENYAK_GPU_LEASE") != "0":
        missing = [k for k in ("gpu", "bench") if held_fd(k, root) is None]
        if missing:
            raise QuietLockError(f"gate: inner invocation without the {' and '.join(missing)} lease descriptor: "
                                 "tools/gpu must hand its fds over (or set TENYAK_GPU_LEASE=0 to debug the lease)")
    return inner


# ---- command lines -------------------------------------------------------
def cli_quiet(argv):
    """`tools/quiet [--] COMMAND [ARGS...]`: one foreground host job, quiet shared."""
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("usage: tools/quiet [--] COMMAND [ARGS...]", file=sys.stderr)
        return 2
    try:
        check_paths()
        reject_inherited(ALL_KINDS, "tools/quiet")
        kind = nested_wrapper(argv, os.environ)
        if kind:
            raise QuietLockError(f"tools/quiet must not wrap tools/{kind} directly: {kind} takes the quiet "
                                 "window itself (a lease inside a lease deadlocks)")
    except QuietLockError as x:
        print(f"quiet: {x}", file=sys.stderr)
        return 1
    prev = install_handlers()
    try:
        with shared(what=" ".join(argv[:1])) as held:
            exec_protected(argv, held)
    except QuietLockError as x:
        print(f"quiet: {x}", file=sys.stderr)
        return 1
    except OSError as x:
        print(f"quiet: cannot run {argv[0]}: {x.strerror or x}", file=sys.stderr)
        return 127 if isinstance(x, FileNotFoundError) else 126
    finally:
        restore_handlers(prev)  # also on a SystemExit or a KeyboardInterrupt unwinding admission
    return 0  # unreachable: exec_protected replaced this process


def cli_gpu_preflight(argv):
    """`tools/gpu`'s entry check: paths, inherited locks and direct nesting, before
    `mkdir`, the bypass or any lock open."""
    mode, cmd = "short", []
    rest = list(argv)
    while rest:
        if rest[0] == "--":
            cmd, rest = rest[1:], []
        elif rest[0] == "--mode" and len(rest) > 1:
            mode, rest = rest[1], rest[2:]
        else:
            cmd, rest = rest, []
    if mode not in ("short", "exclusive"):
        print(f"quiet_lock: unknown mode {mode!r}", file=sys.stderr)
        return 2
    if not cmd:
        print("usage: quiet_lock.py gpu-preflight [--mode short|exclusive] -- COMMAND [ARGS...]", file=sys.stderr)
        return 2
    try:
        check_paths(gpu=True)
        reject_inherited(ALL_KINDS, "tools/gpu")
        kind = nested_wrapper(cmd, os.environ,
                              allow_gate=lambda c, p: inner_gate_ok(c, p, mode == "exclusive", os.environ))
        if kind:
            raise QuietLockError(
                f"tools/gpu must not run tools/{kind} directly" +
                (" (the gate takes the lease itself: run `tools/gate`, not `tools/gpu tools/gate`)"
                 if kind == "gate" else ": a lease inside a lease deadlocks"))
    except QuietLockError as x:
        print(f"gpu: {x}", file=sys.stderr)
        return 1
    return 0


def cli_benchmark(argv):
    """`tools/gpu --exclusive`'s inner step: verify the handoff from the script, then
    exec.  The permitted inner gate runs with the lease descriptors and no quiet
    lock; every other exclusive command takes the exclusive quiet window."""
    cmd = list(argv[1:]) if argv and argv[0] == "--" else list(argv)
    if not cmd:
        print("usage: quiet_lock.py benchmark -- COMMAND [ARGS...]", file=sys.stderr)
        return 2
    try:
        check_paths(gpu=True)
        reject_inherited(("turn", "quiet"), "tools/gpu --exclusive")
        missing = [k for k in ("gpu", "bench") if held_fd(k) is None]
        if missing:
            raise QuietLockError(f"tools/gpu --exclusive handed over no {' and '.join(missing)} lease descriptor")
        gate = nested_wrapper(cmd, os.environ,
                              allow_gate=lambda c, p: inner_gate_ok(c, p, True, os.environ))
        if gate:
            raise QuietLockError(f"tools/gpu --exclusive must not run tools/{gate} directly")
    except QuietLockError as x:
        print(f"gpu: {x}", file=sys.stderr)
        return 1
    if inner_gate_ok(cmd, _program(cmd[0], os.environ.get("PATH")), True, os.environ):
        os.execvp(cmd[0], cmd)  # the lease descriptors stay as the script left them; no quiet lock
    prev = install_handlers()
    try:
        with exclusive(what=" ".join(cmd[:1])) as held:
            exec_protected(cmd, held)
    except QuietLockError as x:
        print(f"gpu: {x}", file=sys.stderr)
        return 1
    except OSError as x:
        print(f"gpu: cannot run {cmd[0]}: {x.strerror or x}", file=sys.stderr)
        return 127 if isinstance(x, FileNotFoundError) else 126
    finally:
        restore_handlers(prev)  # also on a SystemExit or a KeyboardInterrupt unwinding admission
    return 0  # unreachable


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: quiet_lock.py {gpu-preflight|benchmark} ...", file=sys.stderr)
        return 2
    if argv[0] == "gpu-preflight":
        return cli_gpu_preflight(argv[1:])
    if argv[0] == "benchmark":
        return cli_benchmark(argv[1:])
    print(f"quiet_lock: unknown mode {argv[0]!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
