# ParGeMSLR for agents

ParGeMSLR is a C++11 and MPI library with multilevel Schur complement low-rank preconditioners.
To use the library, read the skills in [`skills/`](skills/README.md). This page is for changes to
the library itself.

## Layout

| Path | Content |
|---|---|
| `ParGeMSLR/SRC` | the library: `utils`, `vectors`, `matrices`, `solvers`, `preconditioners`, `interface` (C interface) |
| `ParGeMSLR/INC` | public headers |
| `ParGeMSLR/INTERFACES` | hypre, MFEM and PETSc interfaces |
| `ParGeMSLR/TESTS` | drivers and tests |
| `docs` | usage, options and methods |

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON \
  -DMPIEXEC_PREFLAGS=--oversubscribe
cmake --build build --parallel
cd build && ctest --output-on-failure
```

`--oversubscribe` is an option of Open MPI. Leave it out with another MPI.

## Rules

- The code is C++11 and is compiled for `float`, `double`, `complexs` and `complexd`. New template
  functions need the explicit instantiations at the end of their definition.
- New source files go into both `ParGeMSLR/CMakeLists.txt` and `ParGeMSLR/makefile`.
- A new option needs its place in the parameter array and its default (`SRC/utils/utils.hpp`,
  `utils.cpp`), the readers of the drivers (`TESTS/*/io*.cpp`), the C interface
  (`SRC/interface/pargemslr_c.cpp`) and `docs/options.md`.
- Run the tests with 1, 2 and 4 ranks. A rank can have no rows on the lower levels.
- Say so when a change alters iteration counts or results, even if the tests pass.
- Do not copy code from other libraries. Name the paper that a method comes from.
- Matrix files, build directories and logs do not belong in a commit.
