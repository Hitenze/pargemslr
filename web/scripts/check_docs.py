"""Run the examples of the documentation and compare it with the source.

    python3 web/scripts/check_docs.py [--with hypre,mfem,petsc] [pages...]

Build ParGeMSLR in build/ first, as in BUILDING.md. The script works in a copy
of the repository. A comment in front of a code block says what to do with it:

    <!-- run -->           run it with bash at the root of the repository
    <!-- run: parent -->   run it in the folder that contains the repository
    <!-- run: hypre -->    only with --with hypre, the same for mfem and petsc
    <!-- file: name -->    save it as a file before the commands of the page run
    <!-- output -->        the last command must print these lines in this order
    <!-- output: 1e-8 -->  the same, and the residuals must not be larger than 1e-8
    <!-- api: header -->   the declarations must be in this header

In an output a line "..." stands for any number of lines. Iterations and the
sizes in the table of the levels may differ by one or 5%, real numbers by 5% and
those below 0.01 by a factor of 3, because they depend on the compiler and the
BLAS. All other integers must be the same.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ParGeMSLR"
SHARED = ["README.md", "BUILDING.md", "docs/usage.md", "docs/options.md", "docs/upgrade.md",
          "docs/methods.md", "ParGeMSLR/INTERFACES/README.md", "ParGeMSLR/TESTS/README.md"]
FENCE = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})(?P<info>[^`]*)$")
MARKER = re.compile(r"^<!-- (run|file|output|api)(?:: (.*?))? -->$")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
INTEGER = re.compile(r"[-+]?\d+")
# iterations, and the columns of the table of the levels
COUNT = re.compile(r"iterations:? +(\d+)|(\d+) iterations|\| +(\d+)(?= \|)", re.I)
RESIDUAL = re.compile(rf"(?:residual|rel res):? +({NUMBER.pattern})")

failures = []


def fail(where, message):
    failures.append(where)
    print(f"FAIL {where}: {message}")


def blocks(page):
    """Yield (line, code, marker, argument) for the marked code blocks of a page."""
    lines = page.read_text(encoding="utf-8").splitlines()
    marker, i = None, 0
    while i < len(lines):
        fence = FENCE.match(lines[i])
        if not fence:
            if lines[i].strip():
                marker = MARKER.match(lines[i].strip())
            i += 1
            continue
        start, body = i + 1, []
        i += 1
        while i < len(lines) and lines[i].strip() != fence["fence"]:
            body.append(lines[i][len(fence["indent"]):])
            i += 1
        i += 1
        if marker:
            yield start, "\n".join(body) + "\n", marker[1], marker[2]
        marker = None


def close(expected, got):
    """Real numbers: within 5%, small ones such as residuals within a factor of 3."""
    a, b = float(expected), float(got)
    if abs(a) < 0.01:
        return a == b or (a * b > 0 and 1 / 3 <= a / b <= 3)
    return abs(a - b) <= 0.05 * abs(a)


def close_count(expected, got):
    a, b = int(expected), int(got)
    return a == b or (a * b != 0 and abs(a - b) <= max(1, 0.05 * a))


def same_line(expected, got, tol):
    """The same text and other integers, close real numbers and counts, residuals up to tol."""
    expected, got = " ".join(expected.split()), " ".join(got.split())
    if NUMBER.sub("#", expected) != NUMBER.sub("#", got):
        return False
    counts = {match.start(group) for match in COUNT.finditer(expected)
              for group in (1, 2, 3) if match[group]}
    for a, b in zip(NUMBER.finditer(expected), NUMBER.findall(got)):
        if a.start() in counts:
            same = INTEGER.fullmatch(b) and close_count(a[0], b)
        elif INTEGER.fullmatch(a[0]) or INTEGER.fullmatch(b):
            same = a[0] == b
        else:
            same = close(a[0], b)
        if not same:
            return False
    return all(float(residual) <= tol for residual in RESIDUAL.findall(got))


def missing_line(expected, got, tol):
    """The first expected line that is not in the output, or None."""
    lines, position, skip = got.splitlines(), 0, True
    for line in expected.splitlines():
        if not line.strip():
            continue
        if line.strip() == "...":
            skip = True
            continue
        while position < len(lines) and not lines[position].strip():
            position += 1
        while skip and position < len(lines) and not same_line(line, lines[position], tol):
            position += 1
        if position == len(lines) or not same_line(line, lines[position], tol):
            return line
        position, skip = position + 1, False
    return None


def run(code, **options):
    return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", code], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)


def check_checker():
    """Wrong outputs and failed programs must not pass."""
    line = "error 0, 5 iterations, relative residual 8.05e-09"
    cases = [
        (line, "error 0, 6 iterations, relative residual 9.80e-09", True),
        (line, "error 1, 5 iterations, relative residual 8.05e-09", False),
        (line, "error 0, 9 iterations, relative residual 8.05e-09", False),
        (line, "error 0, 5 iterations, relative residual 2.10e-08", False),
        ("Final rel res: 8.05e-09", "Final rel res:\t2.10e-08", False),
        ("solution00000.sol00001", "solution00000.sol00002", False),
        ("8 ranks, 40 iterations, fill 6.0", "8 ranks, 41 iterations, fill 6.1", True),
        ("8 ranks, 40 iterations, fill 6.0", "7 ranks, 40 iterations, fill 6.0", False),
        ("8 ranks, 40 iterations, fill 6.0", "8 ranks, 40 iterations, fill 9.0", False),
    ]
    for expected, got, same in cases:
        if (missing_line(expected, got, 1e-8) is None) != same:
            fail("check_docs.py", f"'{got}' for '{expected}'")
    if run("(echo 'Number of iterations: 6'; exit 17) | grep iterations").returncode != 17:
        fail("check_docs.py", "a program that fails in a pipe")


def run_examples(pages, features):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OMPI_MCA_rmaps_base_oversubscribe="1",
               PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")
    ran = 0
    with tempfile.TemporaryDirectory() as parent:
        copy = Path(parent, "pargemslr")
        for name in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True).split("\0"):
            if name and (ROOT / name).is_file():
                (copy / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / name, copy / name)
        for build in ROOT.glob("build*"):
            if build.is_dir():
                (copy / build.name).symlink_to(build)
        for page in pages:
            output = None
            for _, code, marker, argument in blocks(page):
                if marker == "file":
                    Path(parent, argument).parent.mkdir(parents=True, exist_ok=True)
                    Path(parent, argument).write_text(code, encoding="utf-8")
            for line, code, marker, argument in blocks(page):
                where = f"{page.relative_to(ROOT)}:{line}"
                if marker == "run":
                    output = None
                    if argument not in (None, "parent") and argument not in features:
                        continue
                    ran += 1
                    result = run(code, env=env, cwd=parent if argument == "parent" else copy)
                    output = result.stdout
                    if result.returncode:
                        fail(where, f"exit code {result.returncode}\n{output[-3000:]}")
                    else:
                        print(f"ok   {where}")
                elif marker == "output" and output is not None:
                    line = missing_line(code, output, float(argument or "inf"))
                    if line is not None:
                        fail(where, f"the output has no line\n{line}\n--- output\n{output[-6000:]}")
    print(f"{ran} examples")


def normalize(code):
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", code, flags=re.S)
    return re.sub(r"\s+", "", code)


def check_declarations(pages):
    count = 0
    for page in pages:
        for line, code, marker, header in blocks(page):
            if marker != "api":
                continue
            source = normalize((SRC / header).read_text(encoding="utf-8", errors="replace"))
            for declaration in re.split(r";\s*\n", re.sub(r"//[^\n]*", "", code)):
                if declaration.strip():
                    count += 1
                    if normalize(declaration) not in source:
                        fail(f"{page.relative_to(ROOT)}:{line}", f"{header} has no {declaration.strip()}")
    print(f"{count} declarations")


def check_names(pages):
    """Every name of the library in the text must be in the source."""
    source = "\n".join(path.read_text(encoding="utf-8", errors="replace")
                       for folder in ("INC", "SRC", "INTERFACES", "TESTS")
                       for path in (SRC / folder).rglob("*") if path.suffix in (".hpp", ".h", ".cpp", ".c", ".txt"))
    source += "\n".join((ROOT / name).read_text() for name in ("CMakeLists.txt", "ParGeMSLR/CMakeLists.txt"))
    known = set(re.findall(r"\w+", source))
    name = re.compile(r"\b(?:Pargemslr|HYPRE_(?:GEMSLR|Init|Finalize)|PCParGeMSLR|PARGEMSLR_|Parallel|Set|Get|k[A-Z])\w+(?!\.\.\.|\w)")
    count = 0
    for page in pages:
        if page.name == "upgrade.md":
            continue
        for code in re.findall(r"`([^`\n]+)`", page.read_text(encoding="utf-8")):
            for word in name.findall(code):
                count += 1
                if word not in known and not word.endswith("_"):
                    fail(str(page.relative_to(ROOT)), f"{word} is not in the source")
    print(f"{count} names")


def check_options():
    """docs/options.md must have the options and defaults of the C interface."""
    program = r"""
    #include "pargemslr_c.h"
    #include <stdio.h>
    int main(int argc, char **argv)
    {
       const char *name; char value[64]; PargemslrSolver solver;
       MPI_Init(&argc, &argv);
       PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
       for(int i = 0 ; i < PargemslrOptionGetCount() ; i ++)
       {
          PargemslrOptionGetDescription(i, &name, NULL, NULL);
          PargemslrSolverGetOption(solver, name, value, sizeof(value));
          printf("%s %s\n", name, value);
       }
       PargemslrSolverDestroy(&solver);
       MPI_Finalize();
       return 0;
    }"""
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "options.cpp").write_text(program)
        cache = (ROOT / "build/CMakeCache.txt").read_text()
        blas = re.search(r"^BLAS_openblas_LIBRARY:\w+=(.*)$", cache, re.M)
        subprocess.run(["mpicxx", "-I", SRC / "INC", "options.cpp", ROOT / "build/ParGeMSLR/libpargemslr.a",
                        blas[1] if blas else "-lopenblas", "-o", "options"], cwd=folder, check=True)
        env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
        library = dict(line.split() for line in subprocess.check_output(
            ["mpirun", "-np", "1", "./options"], cwd=folder, env=env, text=True).splitlines())
    defaults = (SRC / "SRC/utils/utils.cpp").read_text()
    for name, entry in (("kdim", "KDIM"), ("maxits", "MAXITS"), ("tol", "TOL")):
        library[name] = re.search(rf"PARGEMSLR_IO_SOLVER_{entry}\] = (.*);", defaults)[1]

    page = (ROOT / "docs/options.md").read_text(encoding="utf-8")
    documented = {}
    inputs = (SRC / "TESTS/parallel/inputs").read_text().splitlines()
    for row in re.findall(r"^\| `.*\|$", page, re.M):
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if len(cells) != 6:
            continue
        names = [name for cell in re.findall(r"`([^`]+)`", cells[0]) for name in re.split(r",\s*", cell)]
        names = [names[0]] + [re.sub(r"_[a-z]+$", "", names[0]) + n if n.startswith("_") and n[1:] in "befsc"
                              else names[0] + n if n.startswith("_") else n for n in names[1:]]
        lines = [int(number) for number in re.findall(r"\d+", cells[1])]
        in_file = [value for number in lines for value in re.split(rf" +{number}\. ", inputs[number - 1])[0].split()]
        shown = " ".join(re.findall(r"`([^`]+)`", cells[3])).split()
        if lines and shown != in_file and not (len(set(in_file)) == 1 and shown == in_file[:1]) \
                and names[0] != "ilu_lfil_b":  # one value of its line is not used
            fail("docs/options.md", f"{names[0]} is {' '.join(in_file)} in the inputs file, not {' '.join(shown)}")
        values = re.findall(r"`([^`]+)`", cells[4])
        if len(values) == 1:
            values = values[0].split() if len(values[0].split()) == len(names) else values * len(names)
        documented.update(zip(names, values if cells[4] else [None] * len(names)))
    for name, value in library.items():
        if name not in documented:
            if f"`{name}`" not in page:
                fail("docs/options.md", f"no option {name}")
        elif name == "print_level":  # the C interface starts with 0
            continue
        elif documented[name] != value and float(documented[name]) != float(value):
            fail("docs/options.md", f"{name} has the default {value}, not {documented[name]}")
    print(f"{len(library)} options")


def check_references():
    """The papers of README.md and docs/methods.md must be in the bibliography of the site."""
    data = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "web/.vitepress/theme/data").glob("*.json"))
    plain = lambda text: re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]*>", "", text).lower())
    titles = {plain(title) for title in re.findall(r'"title":\s*"([^"]*)"', data)}
    papers = 0
    for name in ("README.md", "docs/methods.md"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if re.match(r"(- |\d+\. )[A-Z]\. .*\d{4}\.$", line):
                papers += 1
                if not any(title in plain(line) for title in titles):
                    fail(name, f"not in the bibliography: {line}")
    print(f"{papers} papers")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--with", dest="features", default="", help="hypre, mfem, petsc")
    parser.add_argument("--no-run", action="store_true", help="only compare with the source")
    parser.add_argument("pages", nargs="*", type=Path)
    args = parser.parse_args()
    pages = [page.resolve() for page in args.pages] or [ROOT / name for name in SHARED] + sorted(
        (ROOT / "web/src").rglob("*.md"))
    check_checker()
    check_declarations(pages)
    check_names(pages)
    if not args.pages:
        check_references()
        check_options()
    if not args.no_run:
        run_examples(pages, args.features.split(","))
    print(f"{len(failures)} failures")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
