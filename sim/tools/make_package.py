"""Pack the ground program for somebody who does not have this repository.

    python tools/make_package.py [--out DIR] [--no-test]

Writes <out>/sakr3-ground-<version>-<commit>.zip with the files listed below, MANIFEST.txt (SHA-256 of each) and
nothing else. Only files that git tracks are packed, so local notes and recordings cannot slip in; a listed file with
changes that are not committed is refused. So is any python file that can command the vehicle: the package only
listens (commands_in in tests/test_unit_groundapp.py). Afterwards the archive is unpacked next to itself and the
program's own tests run from there, to see that nothing is missing; the unpacked copy is removed again.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

# folders and files below sim/
PARTS = ("ground", "client", "analysis", "delivery", "params/outer_loop.parm", "scenarios/defaults.yaml", "scenarios/indoor",
         "runner/__init__.py", "runner/scenario.py", "runner/weighing.py", "sitl_runner.py",
         "tests/test_unit_groundapp.py",
         # not for the site: they arm and fly the simulated vehicle
         *(f":(exclude){p}" for p in ("client/mav.py", "client/ground_loop.py", "client/outer_loop.py", "ground/bridge_sitl.py")))
TESTS = "tests/test_unit_groundapp.py"                 # names commands to show that they are refused
FIRST = "delivery/README.md"                           # also as README.md at the top


def git(*a: str, crlf: str = "true") -> bytes:
    """crlf true: a checkout with Windows line ends does not count as changed, also when asked from Linux."""
    return subprocess.run(["git", "-C", str(SIM), "-c", f"core.autocrlf={crlf}", *a], check=True, capture_output=True).stdout


def files() -> dict[str, bytes]:
    """The listed files as committed."""
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", "HEAD", "--", *PARTS, crlf="false"))) as t:
        return {m.name: t.extractfile(m).read() for m in sorted(t.getmembers(), key=lambda m: m.name) if m.isfile()}


def refuse_commands(data: dict[str, bytes]) -> None:
    sys.path.insert(0, str(SIM / "tests"))
    from test_unit_groundapp import commands_in
    bad = {n: c for n, raw in data.items() if n.endswith(".py") and n != TESTS and (c := commands_in(n, raw))}
    if bad:
        raise SystemExit("not packed, these files can command the vehicle:\n" + "\n".join(f"  {n}: {', '.join(c)}" for n, c in bad.items()))


def pack(out: Path) -> Path:
    dirty = git("status", "--porcelain", "--", *PARTS).decode().strip()
    if dirty:
        raise SystemExit(f"not committed:\n{dirty}")
    from ground import VERSION
    data, commit = files(), git("rev-parse", "--short", "HEAD").decode().strip()
    refuse_commands(data)
    top = f"sakr3-ground-{VERSION}-{commit}"
    out.mkdir(parents=True, exist_ok=True)
    target, sums = out / f"{top}.zip", []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name, raw in {"README.md": data[FIRST], **data}.items():
            z.writestr(f"{top}/{name}", raw)
            sums.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
        z.writestr(f"{top}/MANIFEST.txt", "\n".join(sums) + "\n")
    print(f"{target}: {len(data)} files, {target.stat().st_size / 1024:.0f} KB")
    return target


def check(archive: Path) -> bool:
    """The tests of the program, run from the unpacked archive."""
    work = archive.with_suffix("")
    if work.exists():
        raise SystemExit(f"{work} exists already; please remove it")
    try:
        with zipfile.ZipFile(archive) as z:
            z.extractall(archive.parent)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        env.pop("PYTHONPATH", None)
        r = subprocess.run([sys.executable, TESTS], cwd=work, env=env, capture_output=True, text=True,
                           encoding="utf-8")
        print("\n".join(r.stdout.strip().split("\n")[-3:] if r.returncode == 0 else (r.stdout + r.stderr).strip().split("\n")[-40:]))
        return r.returncode == 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="pack the ground program for the real vehicle")
    ap.add_argument("--out", type=Path, default=SIM / "results" / "packages")
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    z = pack(a.out)
    return 0 if a.no_test or check(z) else 1


if __name__ == "__main__":
    sys.exit(main())
