"""Mirror a remote training box to a local folder and watch it.

Runs on the user's PC. Every --interval seconds it lists the remote paths over ssh,
copies new or changed files (one tar stream per batch, so a single connection), drops
local rolling checkpoints (step_*.pt) that the remote has pruned, and logs one line
per poll to <dest>/sync.log, including failed polls.

It exits so that whoever started it gets notified:
  0  the last line of --status-file matched --until (after a final sync)
  2  the remote has been unreachable for --alert-after minutes
  3  --error-regex matched in --error-log
  4  --max-hours elapsed

Only reads from the remote; nothing is uploaded. Needs ssh and tar on the path.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SSH = r"C:\Windows\System32\OpenSSH\ssh.exe" if sys.platform == "win32" else "ssh"
BEGIN = b"ALBA_SYNC_BEGIN\n"
BATCH_BYTES = 2 << 30


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Remote:
    def __init__(self, a):
        self.base = [SSH, "-p", str(a.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-T", a.host]
        self.root = a.remote_root

    def run(self, cmd: str, timeout: float = 120) -> str:
        """Run `cmd` in the remote root. A missing root or path fails loudly instead of listing nothing."""
        full = f"printf '{BEGIN.decode().strip()}\\n'; cd {self.root} || exit 97; {cmd}"
        p = subprocess.run(self.base + [full], capture_output=True, timeout=timeout)
        out = p.stdout
        if BEGIN not in out:  # never got past the login: unreachable
            raise ConnectionError((p.stderr or b"").decode(errors="replace").strip()[-300:])
        if p.returncode in (97, 98):
            raise FileNotFoundError(f"remote {'root' if p.returncode == 97 else 'path'} missing: "
                                    + out.split(BEGIN, 1)[1].decode(errors="replace").strip()[-200:])
        return out.split(BEGIN, 1)[1].decode(errors="replace")

    def list_files(self, paths: list[str]) -> dict[str, tuple[int, float]]:
        check = "".join(f"[ -e '{p}' ] || {{ echo '{p}'; exit 98; }}; " for p in paths)
        out = self.run(check + f"find {' '.join(paths)} -type f ! -name '*.tmp' "
                       "-printf '%p\\t%s\\t%T@\\n' 2>/dev/null; true")
        files = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                files[parts[0]] = (int(parts[1]), float(parts[2]))
        return files

    def fetch(self, names: list[str], dest: Path) -> None:
        """Stream `names` (relative to the remote root) as one tar into dest."""
        cmd = f"cd {self.root} && tar -cf - -T - 2>/dev/null; true"
        p = subprocess.Popen(self.base + [f"printf '{BEGIN.decode().strip()}\\n'; {cmd}"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def feed():
            p.stdin.write("".join(n + "\n" for n in names).encode())
            p.stdin.close()

        threading.Thread(target=feed, daemon=True).start()
        seen = b""
        while not seen.endswith(BEGIN):  # skip anything a login script prints
            b = p.stdout.read(1)
            if not b:
                p.wait()
                raise ConnectionError("stream closed before the tar started")
            seen = seen[-len(BEGIN):] + b
        try:
            # Each file goes to <name>.part and is renamed only once complete: a connection lost
            # mid-file must not leave a truncated checkpoint under its real name.
            with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
                for m in tf:
                    m = tarfile.data_filter(m, str(dest))  # rejects absolute paths, .., links out
                    if not m.isfile():
                        continue
                    out = dest / m.name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    part = out.with_name(out.name + ".part")
                    src = tf.extractfile(m)
                    with open(part, "wb") as f:
                        while chunk := src.read(1 << 20):
                            f.write(chunk)
                    if part.stat().st_size != m.size:
                        raise tarfile.ReadError(f"short file {m.name}")
                    os.utime(part, (m.mtime, m.mtime))
                    os.replace(part, out)
        finally:
            p.stdout.close()
            p.wait()


def local_state(dest: Path, name: str) -> tuple[int, float] | None:
    f = dest / name
    if not f.is_file():
        return None
    st = f.stat()
    return st.st_size, st.st_mtime


def sync(rem: Remote, a, dest: Path) -> tuple[int, int, int]:
    files = rem.list_files(a.paths)
    todo = []
    for name, (size, mtime) in sorted(files.items()):
        loc = local_state(dest, name)
        if loc is None or loc[0] != size or abs(loc[1] - mtime) > 2:
            todo.append((name, size))
    copied = nbytes = 0
    batch, bsize = [], 0
    for name, size in todo + [(None, 0)]:
        if name is None or (batch and bsize + size > BATCH_BYTES):
            if batch:
                rem.fetch(batch, dest)
                copied += len(batch)
                nbytes += bsize
            batch, bsize = [], 0
        if name is not None:
            batch.append(name)
            bsize += size
    # rolling checkpoints the remote has pruned: drop the local copy too (milestones stay)
    pruned = 0
    for p in a.paths:
        for f in (dest / p).rglob("step_*.pt") if (dest / p).is_dir() else []:
            if f.relative_to(dest).as_posix() not in files:
                f.unlink()
                pruned += 1
    return copied, nbytes, pruned


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="user@address")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--remote-root", default="/workspace")
    ap.add_argument("--paths", nargs="+", required=True, help="paths under --remote-root to mirror")
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--interval", type=float, default=300, help="seconds between polls")
    ap.add_argument("--alert-after", type=float, default=30, help="minutes unreachable before exit 2")
    ap.add_argument("--status-file", default="logs/status", help="remote, relative to --remote-root")
    ap.add_argument("--until", default=None, help="regex on the last status line; exit 0 when it matches")
    ap.add_argument("--error-log", default=None, help="remote log scanned with --error-regex")
    ap.add_argument("--error-regex", default="Traceback|non-finite|OutOfMemory")
    ap.add_argument("--max-hours", type=float, default=72)
    a = ap.parse_args()
    if not a.remote_root.startswith("/"):  # Git Bash rewrites /workspace into a Windows path
        ap.error(f"--remote-root must be a POSIX path, got {a.remote_root!r} "
                 "(from Git Bash, run with MSYS_NO_PATHCONV=1)")

    a.dest.mkdir(parents=True, exist_ok=True)
    logf = open(a.dest / "sync.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{now()} {msg}"
        logf.write(line + "\n")
        logf.flush()

    rem = Remote(a)
    start = last_ok = time.time()
    ever_ok = False
    log(f"start host={a.host}:{a.port} paths={a.paths} interval={a.interval}s")
    while True:
        try:
            probe = f"printf '%s\\n' \"$(tail -n1 {a.status_file} 2>/dev/null)\" \"$(uptime -s)\""
            if a.error_log:
                probe += f"; grep -m1 -E '{a.error_regex}' {a.error_log} 2>/dev/null"
            info = rem.run(probe).splitlines()
            status = info[0] if info else ""
            booted = info[1] if len(info) > 1 else "?"
            error = "\n".join(info[2:]).strip()
            copied, nbytes, pruned = sync(rem, a, a.dest)
            last_ok, ever_ok = time.time(), True
            log(f"ok booted={booted!r} copied={copied} ({nbytes / 2**20:.1f} MiB) pruned={pruned} status={status!r}")
            if error:
                log(f"EXIT error in {a.error_log}: {error}")
                print(f"error in remote log: {error}")
                return 3
            if a.until and re.search(a.until, status):
                log(f"EXIT status matched {a.until!r}")
                print(f"done: {status}")
                return 0
        except Exception as e:  # noqa: BLE001 - any failure is a failed poll, logged and retried
            down = (time.time() - last_ok) / 60
            since = "last ok" if ever_ok else "start, never reached"
            err = " ".join(str(e).split())[-200:]
            log(f"FAIL ({down:.0f} min since {since}) {type(e).__name__}: {err}")
            if down >= a.alert_after:
                log("EXIT unreachable")
                print(f"unreachable for {down:.0f} min (since {since} at "
                      f"{datetime.fromtimestamp(last_ok, timezone.utc):%H:%M} UTC)")
                return 2
        if time.time() - start > a.max_hours * 3600:
            log("EXIT max-hours")
            return 4
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
