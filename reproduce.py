"""Recreate the recorded evaluations and run the test suite in two clean temporary trees."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
GENERATORS = {
    "benchmark_results_v3.9.json": "ceg_synthetic_benchmark.py",
    "real_text_results_v3.9.json": "ceg_real_text_evaluation.py",
    "publication/record_size_v3.9.json": "publication/measure_record_size.py",
    "evaluation39.json": "evaluate39.py",
}
EXERCISES = {
    "final-pairs": "final_pairs",
    "anchor_probe": "anchor_probe",
    "negative_replay": "negative_replay",
    "export_probes": "export_probes",
    "sensitivity": "sensitivity",
}
STEM = "CEG-JOURNAL-MANUSCRIPT-V4"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files():
    # Use only checked-in members. Ignore unrelated checkout metadata.
    pins = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        f = ROOT / name
        require(re.fullmatch("[0-9a-f]{64}", checksum) and name not in pins
                and name == f.resolve().relative_to(ROOT).as_posix()
                and not f.is_symlink() and f.is_file() and digest(f) == checksum, name)
        pins[name] = checksum
    for src, alias in [
            (STEM + ".md", "manuscript.md"), (STEM + ".pdf", "context-evidence-graph.pdf"),
            (STEM + ".pdf", "publication/" + STEM + ".pdf"),
            ("benchmark_results_v3.9.json", "benchmark_results.json"),
            ("real_text_results_v3.9.json", "real_text_results.json"),
            ("publication/record_size_v3.9.json", "publication/record_size.json")]:
        require(src in pins and pins[src] == pins.get(alias), "alias mismatch: " + alias)
    require(pins.get("reproduce.py") == digest(Path(__file__)), "unlisted reproduction code")
    return pins


def replay(pins, optimize, build_pdf):
    flags = ["-B", "-O"] if optimize else ["-B"]
    generated = set(GENERATORS) | {f"audit/{k}.json" for k in EXERCISES}
    if build_pdf:
        generated |= {f"{STEM}.pdf", f"publication/{STEM}.pdf", f"publication/{STEM}.typ",
                      "publication/figures/fig3_empirical_summary.pdf",
                      "publication/figures/fig3_empirical_summary.png",
                      "publication/figures/fig3_empirical_summary.svg"}
    require(generated <= set(pins), "missing result pins")
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        work = scratch / "run"
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=folder, TMPDIR=folder,
                   PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUTF8="1")
        for name in sorted(set(pins) - generated):
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            require(digest(target) == pins[name], name)

        def run(*args):
            process = subprocess.run([sys.executable, *flags, *args], cwd=work, env=env,
                                     stdin=subprocess.DEVNULL, capture_output=True, text=True)
            require(process.returncode == 0, f"{args}\n{process.stdout[-500:]}\n{process.stderr[-3000:]}")
            return process

        def check(name):
            p = work / name
            require(not p.is_symlink() and p.is_file() and digest(p) == pins[name], name)
            print(*flags, name, pins[name], flush=True)

        for name, program in GENERATORS.items():
            require(not (work / name).exists(), name)
            run(program)
            check(name)
        for name, program in EXERCISES.items():
            result = run("audit/" + program + ".py")
            output = f"audit/{name}.json"
            with (work / output).open("x", encoding="utf-8", newline="\n") as f:
                f.write(result.stdout)
            check(output)
        run("publication/measure_record_size.py", "--check", STEM + ".md")
        run("ceg_reference.py", "verify", "examples/pinned_example.json", "--evidence-only",
            "--expected-sha256", pins["examples/pinned_example.json"])
        if build_pdf:
            print(run("publication/build.py").stdout.strip(), flush=True)
            for name in sorted(generated):
                if name.endswith((".pdf", ".typ", ".svg", ".png")):
                    check(name)
        log = run("-m", "unittest", "discover", "-s", "tests").stderr
        print(*flags, log.strip(), flush=True)
        require(re.findall(r"^Ran (\d+) tests? in ", log, re.M) == ["122"]
                and log.strip().splitlines()[-1] == "OK", "incomplete tests")
        generated_names = {f.relative_to(work).as_posix() for f in work.rglob("*") if f.is_file()}
        require(generated_names == set(pins), "unexpected scratch tree")
        for name, checksum in pins.items():
            require(not (work / name).is_symlink() and digest(work / name) == checksum, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also rebuild and compare the Typst and PDF bytes")
    args = parser.parse_args()
    print(sys.version.split()[0], "PDF replay", args.pdf, flush=True)
    pins = files()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, pins, optimize, args.pdf) for optimize in (False, True)]
        for job in jobs:
            job.result()
    require(files() == pins, "source tree changed during tests")
    print("Both runs match the recorded results.")


if __name__ == "__main__":
    main()
