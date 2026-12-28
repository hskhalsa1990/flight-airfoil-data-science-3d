"""Run each calculator whose tool is installed and compare the output with 14.97."""
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp())
EXE = str(TMP / "co2")
RUNNERS = {
    "co2.janet": [["janet", "co2.janet"]],
    "co2.io": [["io", "co2.io"]],
    "co2.rexx": [["rexx", "co2.rexx"]],
    "co2.zsh": [["zsh", "co2.zsh"]],
    "co2.gp": [["gnuplot", "co2.gp"]],
    "co2.nu": [["nu", "co2.nu"]],
    "co2.bc": [["bc", "-q", "co2.bc"]],
    "co2.mk": [["make", "-s", "-f", "co2.mk"]],
    "co2.ps": [["gs", "-q", "-dNODISPLAY", "-dBATCH", "co2.ps"]],
    "co2.swift": [["swift", "co2.swift"]],
    "co2.ex": [["elixir", "co2.ex"]],
    "co2.erl": [["escript", "co2.erl"]],
    "co2.clj": [["clojure", "-M", "co2.clj"]],
    "co2.groovy": [["groovy", "co2.groovy"]],
    "co2.ps1": [["pwsh", "-File", "co2.ps1"]],
    "co2.coffee": [["coffee", "co2.coffee"]],
    "co2.cr": [["crystal", "run", "co2.cr"]],
    "co2.fsx": [["dotnet", "fsi", "co2.fsx"]],
    "co2.hs": [["runghc", "co2.hs"]],
    "co2.lisp": [["sbcl", "--script", "co2.lisp"]],
    "co2.ml": [["ocaml", "co2.ml"]],
    "co2.c": [["gcc", "co2.c", "-o", EXE], [EXE]],
    "co2.cpp": [["g++", "co2.cpp", "-o", EXE], [EXE]],
    "co2.f90": [["gfortran", "co2.f90", "-o", EXE], [EXE]],
    "Co2.java": [["java", "Co2.java"]],
    "co2.js": [["node", "co2.js"]],
    "co2.pl": [["perl", "co2.pl"]],
    "co2.sh": [["bash", "co2.sh"]],
    "co2.rb": [["ruby", "co2.rb"]],
    "co2.php": [["php", "co2.php"]],
    "co2.lua": [["lua", "co2.lua"]],
    "co2.go": [["go", "run", "co2.go"]],
    "co2.r": [["Rscript", "co2.r"]],
    "co2.jl": [["julia", "co2.jl"]],
    "co2.tcl": [["tclsh", "co2.tcl"]],
    "co2.awk": [["awk", "-f", "co2.awk"]],
    "co2.dart": [["dart", "run", "co2.dart"]],
    "co2.rkt": [["racket", "co2.rkt"]],
    "co2.raku": [["raku", "co2.raku"]],
}


def check(steps):
    if not shutil.which(steps[0][0]):
        return "skipped (not installed)"
    for step in steps:
        r = subprocess.run(step, cwd=HERE, capture_output=True, text=True, timeout=120)
        if r.returncode:
            return "FAILED: " + r.stderr.strip()[:200]
    return "OK" if r.stdout.strip() == "14.97" else f"WRONG: {r.stdout.strip()}"


if __name__ == "__main__":
    for name, steps in RUNNERS.items():
        print(f"{name:10} {check(steps)}")
