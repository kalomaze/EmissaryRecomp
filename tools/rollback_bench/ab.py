#!/usr/bin/env python3
"""A/B comparisons on the rollback benchmark: is this change faster, and is the game still exact?

    ab.py ab base=origin/master new=../my-worktree             # build both (or reuse), run, compare
    ab.py ab base=origin/master new=. --until 0.5              # add rounds until the answer is within 0.5 %
    ab.py ab a=some/native b=some/native:BRAWL_SWITCH=0        # one binary, two environments
    ab.py ab base=origin/master new=my-branch dolphin=dolphin  # Dolphin as one more config
    ab.py check my-branch                                      # one replay, once: does it still match the replay?
    ab.py build my-branch                                      # build only, print the binary's folder
    ab.py log                                                  # earlier comparisons
    ab.py bins                                                 # binaries kept

A config is NAME=WHAT[:K=V,K=V]. WHAT is a source tree (a checkout or worktree, with its uncommitted changes), a git
ref of this repository, a folder holding a built WiiCompiled, or `dolphin`. K=V are environment variables for that
config's runs. The first config is the baseline.

What it does that running bench.py by hand does not:

- Builds are keyed by content. A tree or ref is built with its own tools/build.py and the binary is kept under a key
  made from the sources build.py stages, the build's arguments and environment, the core and the code-variant
  spec. The same sources are never built twice, whoever asks, so a baseline is built once.
- Builds share one build folder (a slot), so going from one tree to the next is an incremental build.
- Runs are interleaved: every round runs every config on every replay, in an order that changes each time, so drift
  over the campaign lands on all configs alike. Results are compared in pairs (same replay, same round).
- The result is a difference with a 95 % interval and a verdict (faster, slower, or no difference resolved), not two
  means. With --until, rounds are added until every interval is narrower than the given width (or --max-rounds).
  The interval's width alone decides when to stop: stopping as soon as it excludes zero would report a difference
  that is not there in about 15 % of same-binary comparisons at 8 rounds (24 % at 20), not 5 %.
- A run only counts when it matches the replay's checksums. Any run that does not (or fails) makes the comparison fail.
- Runs get the caller's environment without its BRAWL_* variables (BRAWL_ONLINE_ROOT stays): give a switch to a
  config as NAME=WHAT:K=V so both sides of a comparison say what they ran with.
- Linux only (fcntl, taskset, cp --reflink), as bench.py.
- Every run goes to a ledger and every comparison is kept; a comparison of the same two binaries done before is shown.

Machine setup (paths, CPU sets, locks, replays) is read from <work>/ab.json, which is not part of the repository:

    {"game": "...", "brawl_online": "<instrumented core copy>", "userdata": "<prepared UserData>",
     "replays": ["a.brep", "..."], "cmake": "cmake",
     "code_variants": null, "jobs": 8, "distance": 4, "build_cpus": null, "run_cpus": null,
     "path_prepend": null, "build_lock": null, "bench_lock": null, "quiet": true, "seed": null, "build_args": []}

The first five are required. build_cpus and run_cpus pin builds and runs (taskset lists); unpinned runs vary much
more. The locks are files: one build and one campaign run at a time, across everything that uses the same files.
A campaign also holds the build lock, so nothing builds while it measures ("quiet": false turns that off).
seed is an earlier build folder whose downloaded toolchain a new slot starts with.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    sys.exit("ab.py: Linux only (it locks with fcntl, pins with taskset, copies with cp --reflink), as bench.py")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (the runner beside this file)

KINDS = ("update", "shown_frame", "resim_frame", "save", "load")
HARNESS = "wiicompiled/runtime/brawl_online/brawl_online_harness.cpp"
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def die(message: str):
    sys.exit(f"ab.py: {message}")


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Setup:
    def __init__(self, work: Path):
        self.work = work.resolve()
        path = self.work / "ab.json"
        if not path.exists():
            die(f"{path} is missing: see the top of {Path(__file__).name} for what goes in it")
        c = json.loads(path.read_text())
        missing = [k for k in ("game", "brawl_online", "userdata", "replays", "cmake") if not c.get(k)]
        if missing:
            die(f"{path}: missing {', '.join(missing)}")
        self.c = c
        self.home = self.work / "ab"
        self.bins = self.home / "bins"
        self.slots = self.home / "slots"
        self.bins.mkdir(parents=True, exist_ok=True)
        self.distance = int(c.get("distance", 4))

    def path(self, key: str) -> Path | None:
        return Path(self.c[key]).expanduser().resolve() if self.c.get(key) else None

    def pinned(self, key: str) -> list[str]:
        return ["taskset", "-c", self.c[key]] if self.c.get(key) else []

    def lock(self, key: str, what: str):
        """Holds the file lock named by `key` until the returned file is closed. No lock configured: nothing held."""
        if not self.c.get(key):
            return open(os.devnull)
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for the {what} lock ...", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        return f

    def replays(self) -> list[bench.Replay]:
        return [bench.Replay(Path(p).expanduser()) for p in self.c["replays"]]


# ------------------------------------------------------------------------------------------------ builds


def staged_files(tree: Path) -> list[str]:
    """The files tools/build.py stages from a tree: what a build's result depends on."""
    raw = subprocess.check_output(["git", "-C", str(tree), "ls-files", "-co", "--exclude-standard", "-z"])
    names = [os.fsdecode(x) for x in raw.split(b"\0") if x]
    return sorted(
        n for n in names
        if (n.startswith(("wiicompiled/", "tools/disc-extract/")) or n == "tools/build.py")
        and (tree / n).is_file()
    )


def build_environment() -> dict[str, str]:
    """Translator and build switches come from the environment: they are part of what is built."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MKW_", "EMISSARY_"))}


def source_key(setup: Setup, tree: Path, build_args: list[str]) -> str:
    h = hashlib.sha256()
    for name in staged_files(tree):
        h.update(name.encode() + b"\0" + bytes.fromhex(file_sha(tree / name)))
    core = setup.path("brawl_online")
    stamp = core / ".brawl-online-commit"
    session = core / "core/src/Rollback/GameplaySession.cpp"
    variants = setup.path("code_variants")
    h.update(json.dumps({
        "core": stamp.read_text().split()[0] if stamp.exists() else None,
        "session": file_sha(session) if session.exists() else None,
        "variants": file_sha(variants) if variants else None,
        "game": str(setup.path("game")),  # the disc's main.dol and modules are translated into the binary
        "args": list(setup.c.get("build_args", [])) + build_args,
        "env": build_environment(),
    }, sort_keys=True).encode())
    return h.hexdigest()


def git(tree: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def export_ref(setup: Setup, ref: str, slot: str) -> Path:
    """A ref's files in a folder of their own, as a tree build.py accepts (it lists a tree's files with git)."""
    tree = setup.slots / slot / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(ROOT), "archive", ref], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(tree)], stdin=archive.stdout, check=True)
    if archive.wait():
        die(f"git archive {ref} failed")
    subprocess.run(["git", "-C", str(tree), "init", "-q"], check=True)
    return tree


def snapshot(setup: Setup, native: Path, key: str, source: dict) -> Path:
    d = setup.bins / key[:12]
    if (d / "WiiCompiled").exists():
        return d
    partial = setup.bins / f".{key[:12]}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    subprocess.run(["cp", "--reflink=auto", str(native / "WiiCompiled"), str(partial / "WiiCompiled")], check=True)
    for name in ("Sys", "wii_bootstrap"):
        if (native / name).is_dir():
            shutil.copytree(native / name, partial / name, symlinks=True)
    for name in ("dsp_coef.bin", "CMakeCache.txt", "portable.txt"):
        if (native / name).exists():
            shutil.copyfile(native / name, partial / name)
    os.symlink(setup.path("userdata"), partial / "UserData")
    (partial / "source.json").write_text(json.dumps(
        {"key": key, "kept_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **source}, indent=1))
    partial.rename(d)
    return d


def build(setup: Setup, what: str, slot: str, build_args: list[str]) -> tuple[Path, str, dict]:
    """Returns (binary folder, key, source) for a tree or ref, building only when no binary has that key."""
    lock = None
    if Path(what).is_dir():
        tree = Path(what).resolve()
        source = {"tree": tree.name, "commit": git(tree, "rev-parse", "--short=10", "HEAD"),
                  "branch": git(tree, "rev-parse", "--abbrev-ref", "HEAD"),
                  "dirty": bool(git(tree, "status", "--porcelain", "--", "wiicompiled", "tools/build.py"))}
    else:
        commit = git(ROOT, "rev-parse", "--verify", "--short=10", f"{what}^{{commit}}")
        if not commit:
            die(f"{what}: not a folder, and not a git ref of this repository")
        lock = setup.lock("build_lock", "build")  # the export uses the slot
        tree = export_ref(setup, what, slot)
        source = {"ref": what, "commit": commit, "dirty": False}
    if "gprb_synctest" not in (tree / HARNESS).read_text(errors="replace"):
        die(f"{what}: its harness has no gprb_synctest (it predates the rollback benchmark); rebase it onto master")
    key = source_key(setup, tree, build_args)
    kept = setup.bins / key[:12]
    if (kept / "WiiCompiled").exists():
        print(f"{what}: binary {key[:12]} is already built", flush=True)
        return kept, key, source
    lock = lock or setup.lock("build_lock", "build")
    out = setup.slots / slot / "build"
    seed = setup.path("seed")
    if not out.exists():
        out.mkdir(parents=True)
        for name in ("dotnet", "nuget", "downloads"):  # the toolchain build.py would download again
            if seed and (seed / name).is_dir():
                subprocess.run(["cp", "-a", "--reflink=auto", str(seed / name), str(out / name)], check=True)
    env = dict(os.environ, CCACHE_BASEDIR=str(out), CCACHE_NOHASHDIR="true")
    if setup.c.get("path_prepend"):
        env["PATH"] = f"{setup.c['path_prepend']}:{env['PATH']}"
    cmd = [*setup.pinned("build_cpus"), sys.executable, str(tree / "tools/build.py"), "--game", str(setup.path("game")),
           "--build-dir", str(out), "--cmake", setup.c["cmake"], "--jobs", str(setup.c.get("jobs", 8)),
           "--brawl-online", str(setup.path("brawl_online"))]
    if setup.path("code_variants"):
        cmd += ["--code-variants", str(setup.path("code_variants"))]
    cmd += list(setup.c.get("build_args", [])) + build_args
    log = setup.slots / slot / f"build-{key[:12]}.log"
    print(f"{what}: building {key[:12]} in slot {slot} (log: {log})", flush=True)
    began = time.monotonic()
    with log.open("w") as f:
        code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        print("".join(log.read_text(errors="replace").splitlines(keepends=True)[-25:]))
        die(f"{what}: the build failed")
    print(f"{what}: built in {(time.monotonic() - began) / 60:.1f} min", flush=True)
    d = snapshot(setup, out / "native", key, source)
    lock.close()
    return d, key, source


def resolve(setup: Setup, what: str, slot: str, build_args: list[str]) -> dict:
    if what == "dolphin":
        manifest = setup.work / "dolphin/manifest.json"
        if not manifest.exists():
            die("no Dolphin is built here (bench.py dolphin-build, bench.py prepare)")
        return {"engine": "dolphin", "bin": None, "key": "dolphin-" + file_sha(manifest)[:12], "source": {}}
    p = Path(what)
    for native in (p, p / "native"):
        if (native / "WiiCompiled").is_file():
            key = file_sha(native / "WiiCompiled")
            d = snapshot(setup, native, key, {"binary": native.resolve().name})
            return {"engine": "recomp", "bin": d, "key": key, "source": json.loads((d / "source.json").read_text())}
    if re.fullmatch(r"[0-9a-f]{12}", what) and (setup.bins / what / "WiiCompiled").exists():
        source = json.loads((setup.bins / what / "source.json").read_text())
        return {"engine": "recomp", "bin": setup.bins / what, "key": source["key"], "source": source}
    d, key, source = build(setup, what, slot, build_args)
    return {"engine": "recomp", "bin": d, "key": key, "source": source}


def parse_config(setup: Setup, text: str, slot: str, build_args: list[str]) -> dict:
    name, eq, rest = text.partition("=")
    if not eq:
        name, rest = re.sub(r"[^A-Za-z0-9]+", "-", text.partition(":")[0]).strip("-")[-24:], text
    what, _, envs = rest.partition(":")
    env = {}
    for item in filter(None, envs.split(",")):
        k, sep, v = item.partition("=")
        if not sep or not k:
            die(f"{text}: bad K=V '{item}'")
        env[k] = v
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        die(f"{text}: a config's name is letters, digits, '_', '.', '-'")
    return {"name": name, "what": what, "env": env, **resolve(setup, what, slot, build_args)}


# ------------------------------------------------------------------------------------------------ runs


def run_one(setup: Setup, ident: str, job: dict, replay: bench.Replay, rnd: int, a, log) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BRAWL_") or k == "BRAWL_ONLINE_ROOT"}
    campaign = f"ab-{ident}-{job['name']}"
    cmd = [*setup.pinned("run_cpus"), sys.executable, str(HERE / "bench.py"), "--work", str(setup.work), "run",
           "--engine", job["engine"], "--replay", str(replay.path), "--distance", str(setup.distance), "--round",
           str(rnd), "--campaign", campaign, "--first", str(a.first), "--last", str(a.last), "--force"]
    if job["engine"] == "recomp":
        env.update(job["env"])
        cmd += ["--recomp", str(job["bin"])]
    log.write(f"\n+ {job['name']} {replay.tag} r{rnd} {' '.join(f'{k}={v}' for k, v in job['env'].items())}\n")
    log.flush()
    subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    path = setup.work / "runs" / campaign / f"{job['engine']}-{replay.tag}-d{setup.distance}-r{rnd}" / "result.json"
    result = json.loads(path.read_text()) if path.exists() else {"valid": False, "error": "no result was written"}
    metrics = {k: v["mean_ms"] for k, v in result.get("metrics", {}).items() if k in KINDS}
    row = {"ab": ident, "name": job["name"], "engine": job["engine"], "key": job["key"], "env": job["env"],
           "source": job["source"], "replay": replay.tag, "round": rnd, "distance": setup.distance,
           "window": [a.first, a.last], "valid": bool(result.get("valid")), "ms": metrics,
           "error": result.get("error"), "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with (setup.home / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    update = metrics.get("update")
    print(f"  r{rnd} {replay.tag[:6]} {job['name']:<18} "
          + (f"{update:7.3f} ms/update" if row["valid"] and update else f"INVALID ({row['error']})"), flush=True)
    return row


def interval(logs: list[float]) -> tuple[float, float, float]:
    """Mean of paired log ratios and its 95 % interval, as fractions."""
    m = statistics.fmean(logs)
    if len(logs) < 2:
        return math.expm1(m), -math.inf, math.inf
    t = T95[len(logs) - 2] if len(logs) - 2 < len(T95) else 1.96
    hw = t * statistics.stdev(logs) / math.sqrt(len(logs))
    return math.expm1(m), math.expm1(m - hw), math.expm1(m + hw)


def compare(rows: list[dict], base: str, name: str) -> dict:
    by = {(r["name"], r["replay"], r["round"]): r for r in rows if r["valid"]}
    out = {}
    for kind in KINDS:
        logs = []
        for (n, replay, rnd), r in by.items():
            b = by.get((base, replay, rnd))
            if n == name and b and r["ms"].get(kind) and b["ms"].get(kind):
                logs.append(math.log(r["ms"][kind] / b["ms"][kind]))
        if logs:
            mean, lo, hi = interval(logs)
            out[kind] = {"mean": mean, "lo": lo, "hi": hi, "median": math.expm1(statistics.median(logs)),
                         "wins": sum(x < 0 for x in logs), "n": len(logs)}
    return out


def verdict(c: dict) -> str:
    u = c.get("update")
    if not u or u["n"] < 2:
        return "too few pairs"
    if u["hi"] < 0:
        return "faster"
    if u["lo"] > 0:
        return "slower"
    return f"no difference resolved (within {100 * max(-u['lo'], u['hi']):.2f} %)"


def resolved(rows: list[dict], jobs: list[dict], width: float) -> bool:
    """Every comparison's update interval is narrower than +-width. Only the width: a rule that also stops when the
    interval excludes zero looks at the answer after every round and so finds differences that are not there."""
    for job in jobs[1:]:
        if any(not r["valid"] for r in rows if r["name"] == job["name"]):
            continue  # an invalid config is decided already
        u = compare(rows, jobs[0]["name"], job["name"]).get("update")
        if not u or u["n"] < 2:
            return False
        if (u["hi"] - u["lo"]) / 2 > width:
            return False
    return True


def pct(x: float) -> str:
    return f"{100 * x:+.2f} %" if math.isfinite(x) else "   ?"


def report(setup: Setup, ident: str, jobs: list[dict], rows: list[dict], a, wall: float) -> int:
    replays = sorted({r["replay"] for r in rows})
    print(f"\ndistance {setup.distance}, game frames [{a.first}, {a.last}), ms per update "
          f"(mean of the valid runs' means), {wall / 60:.1f} min")
    print(f"{'config':<20} {'update':>7} " + " ".join(f"{t[:6]:>7}" for t in replays)
          + f" {'shown':>7} {'resim':>7} {'save':>6} {'load':>6}  valid")

    def mean(name, kind, replay=None):
        v = [r["ms"][kind] for r in rows
             if r["name"] == name and r["valid"] and kind in r["ms"] and replay in (None, r["replay"])]
        return statistics.fmean(v) if v else None

    def cell(x, width=7):
        return f"{x:{width}.3f}" if x is not None else " " * (width - 1) + "-"

    summary = {"id": ident, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "distance": setup.distance, "window": [a.first, a.last], "configs": [], "comparisons": []}
    bad = 0
    for job in jobs:
        mine = [r for r in rows if r["name"] == job["name"]]
        valid = sum(r["valid"] for r in mine)
        bad += len(mine) - valid
        print(f"{job['name']:<20} {cell(mean(job['name'], 'update'))} "
              + " ".join(cell(mean(job["name"], "update", t)) for t in replays)
              + f" {cell(mean(job['name'], 'shown_frame'))} {cell(mean(job['name'], 'resim_frame'))}"
              + f" {cell(mean(job['name'], 'save'), 6)} {cell(mean(job['name'], 'load'), 6)}  {valid}/{len(mine)}")
        summary["configs"].append({"name": job["name"], "engine": job["engine"], "key": job["key"], "env": job["env"],
                                   "source": job["source"], "valid": valid, "runs": len(mine),
                                   "ms": {k: mean(job["name"], k) for k in KINDS}})
    print()
    for job in jobs[1:]:
        c = compare(rows, jobs[0]["name"], job["name"])
        v = verdict(c)
        if any(not r["valid"] for r in rows if r["name"] == job["name"]):
            v = "INVALID: a run failed or differs from the replay (below)"
        summary["comparisons"].append({"name": job["name"], "base": jobs[0]["name"], "verdict": v, "kinds": c})
        print(f"{job['name']} against {jobs[0]['name']}: {v}")
        for kind in ("update", "shown_frame", "resim_frame", "load"):
            if kind in c:
                k = c[kind]
                print(f"  {kind:<12} {pct(k['mean'])}  95 % interval {pct(k['lo'])} to {pct(k['hi'])}"
                      f"  median {pct(k['median'])}  wins {k['wins']}/{k['n']}")
    for r in rows:
        if not r["valid"]:
            print(f"INVALID {r['name']} {r['replay']} r{r['round']}: {r['error']}")
    (setup.home / f"{ident}.json").write_text(json.dumps(summary, indent=1))
    return 2 if bad else 0


def earlier(setup: Setup, jobs: list[dict], a) -> None:
    """Says so when the same two binaries, in the same environments, were compared before."""
    def same(c, job):
        return c["key"] == job["key"] and c["env"] == job["env"]

    for path in sorted(setup.home.glob("*.json")):
        s = json.loads(path.read_text())
        if s.get("distance") != setup.distance or s.get("window") != [a.first, a.last]:
            continue
        configs = {c["name"]: c for c in s.get("configs", [])}
        for comp in s.get("comparisons", []):
            b, n = configs.get(comp["base"]), configs.get(comp["name"])
            u = comp["kinds"].get("update")
            for job in jobs[1:]:
                if b and n and u and same(b, jobs[0]) and same(n, job):
                    print(f"measured before ({s['id']}, {s['at_utc'][:10]}): {job['name']} against {jobs[0]['name']} "
                          f"{pct(u['mean'])} ({pct(u['lo'])} to {pct(u['hi'])}, {u['n']} pairs): {comp['verdict']}")


def campaign(setup: Setup, jobs: list[dict], replays: list[bench.Replay], a, ident: str) -> int:
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        die("two configs have the same name")
    if not setup.c.get("run_cpus"):
        print("warning: no run_cpus in ab.json: unpinned runs vary much more from run to run", file=sys.stderr)
    earlier(setup, jobs, a)
    rows: list[dict] = []
    lock = setup.lock("bench_lock", "benchmark")
    # A build running beside a campaign, even on other CPUs, makes runs vary several times more: hold builds off too.
    quiet = setup.lock("build_lock", "build (no builds during a campaign)") if setup.c.get("quiet", True) else None
    began = time.monotonic()
    with (setup.home / f"{ident}.log").open("w") as log:
        rnd = 0
        while True:
            for i, replay in enumerate(replays):
                k = (rnd + i) % len(jobs)  # another order for every replay and every round
                for job in jobs[k:] + jobs[:k]:
                    rows.append(run_one(setup, ident, job, replay, rnd, a, log))
            rnd += 1
            if a.until is None:
                if rnd >= a.rounds:
                    break
            elif rnd >= a.max_rounds or (rnd >= min(2, a.max_rounds) and resolved(rows, jobs, a.until / 100)):
                break
    if quiet:
        quiet.close()
    lock.close()
    return report(setup, ident, jobs, rows, a, time.monotonic() - began)


# ------------------------------------------------------------------------------------------------ commands


def cmd_ab(setup: Setup, a) -> int:
    if len(a.configs) < 2:
        die("give at least two configs: the first is the baseline")
    jobs = [parse_config(setup, c, a.slot, a.build_arg) for c in a.configs]
    return campaign(setup, jobs, setup.replays(), a, a.id or time.strftime("%m%d-%H%M%S"))


def cmd_check(setup: Setup, a) -> int:
    job = parse_config(setup, a.config, a.slot, a.build_arg)
    a.until, a.rounds = None, 1
    replays = setup.replays()
    return campaign(setup, [job], replays if a.all else replays[:1], a, a.id or time.strftime("check-%m%d-%H%M%S"))


def cmd_build(setup: Setup, a) -> int:
    for c in a.configs:
        print(parse_config(setup, c, a.slot, a.build_arg)["bin"])
    return 0


def cmd_log(setup: Setup, a) -> int:
    paths = sorted(setup.home.glob("*.json"), key=lambda p: p.stat().st_mtime)[-a.count:]
    for path in paths:
        s = json.loads(path.read_text())
        for comp in s.get("comparisons", []):
            u = comp["kinds"].get("update")
            if u:
                print(f"{s['at_utc'][:16]} {s['id']:<18} {comp['name']} against {comp['base']}: {pct(u['mean'])} "
                      f"({pct(u['lo'])} to {pct(u['hi'])}, {u['n']} pairs)  {comp['verdict']}")
    return 0


def cmd_bins(setup: Setup, a) -> int:
    for d in sorted(setup.bins.iterdir(), key=lambda p: p.stat().st_mtime):
        if (d / "source.json").exists():
            s = json.loads((d / "source.json").read_text())
            where = s.get("ref") or s.get("tree") or s.get("binary") or "?"
            print(f"{d.name}  {s.get('kept_at_utc', '')[:16]}  {where}"
                  f"{' ' + s['commit'] if s.get('commit') else ''}{' +changes' if s.get('dirty') else ''}")
    return 0


def default_work() -> Path:
    """The main checkout's work folder, also when this file runs from another worktree of it."""
    common = git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent / "build/rollback-bench" if common else bench.DEFAULT_WORK


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=default_work(), help="default: the main checkout's build/rollback-bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    def building(s):
        s.add_argument("--slot", default="main", help="the build folder to build in (default: one for everything)")
        s.add_argument("--build-arg", action="append", default=[], help="one more argument for tools/build.py")

    def running(s):
        s.add_argument("--first", type=int, default=600, help="first game frame measured")
        s.add_argument("--last", type=int, default=2400, help="game frame the window ends before")
        s.add_argument("--id", help="names the comparison (default: the time)")

    s = sub.add_parser("ab", help="compare configs; the first is the baseline")
    s.add_argument("configs", nargs="+", metavar="NAME=WHAT[:K=V,...]")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--until", type=float, metavar="PERCENT",
                   help="add rounds until every difference is known within +-this many percent")
    s.add_argument("--max-rounds", type=int, default=8, help="with --until")
    building(s), running(s)
    s = sub.add_parser("check", help="one run: does the game still match the replay?")
    s.add_argument("config", metavar="[NAME=]WHAT[:K=V,...]")
    s.add_argument("--all", action="store_true", help="every replay, not only the first")
    building(s), running(s)
    s = sub.add_parser("build", help="build (or find) binaries and print their folders")
    s.add_argument("configs", nargs="+", metavar="[NAME=]WHAT")
    building(s)
    s = sub.add_parser("log", help="earlier comparisons")
    s.add_argument("--count", type=int, default=30)
    sub.add_parser("bins", help="binaries kept")
    a = p.parse_args()
    setup = Setup(a.work)
    return {"ab": cmd_ab, "check": cmd_check, "build": cmd_build, "log": cmd_log, "bins": cmd_bins}[a.cmd](setup, a)


if __name__ == "__main__":
    sys.exit(main())
