---
name: tune-pargemslr
description: Choose ParGeMSLR options and fix slow convergence, stagnation, NaN, slow setup or high memory use of its GeMSLR, ESCHUR and block Jacobi preconditioners. Use when FGMRES with ParGeMSLR needs too many iterations or does not converge, or when options such as ilu_droptol, lr_rank, nlev, ncomp, matching or lr_block_size have to be set in an inputs file, in C++, or through hypre, MFEM or PETSc.
license: LGPL-2.1
---

# Tune ParGeMSLR

Paths are relative to the root of the ParGeMSLR repository. `docs/options.md` has every option,
its values and its defaults, and measured iteration counts under "Where to start". Read it before
you set an option that is not named here. To build and run, use the `use-pargemslr` skill.

## First find out what runs

1. Print the levels and the iterations: `print_level` 1 (line 35 of `inputs`). The output names the
   preconditioner (`Setup Parallel GeMSLR`, `BJ` or `EsMSLR`). Look also for `Can't open
   file.` and `Error in inputs format`: the run then goes on with library defaults.
2. Note the iterations, the last relative residual, the fill of the ILU and of the low-rank
   correction, and the setup and solve times.
3. With an interface, check that the options are not the defaults. The interfaces start with
   `global_precond BJ`. Reading `ParGeMSLR/TESTS/parallel/inputs` gives them the options of the
   drivers.
4. Check the build: `CMAKE_BUILD_TYPE=Release` and `PARGEMSLR_ENABLE_BLAS=ON`.

## Then change one thing at a time

Copy `ParGeMSLR/TESTS/parallel/inputs` and edit the values in front of the line number. The line
number decides which option is read. With a line added or removed the driver prints one message and
uses the library defaults from there on.

| Symptom | Try, in this order |
|---|---|
| Too many iterations, or stagnation | `GEMSLR` on line 1 with `1` on line 2, if not set; drop tolerances `1e-4`, then `1e-5`, on line 16; rank 64 on line 23; a larger `kdim` on line 8 if the run restarts |
| Inf, NaN, or a residual that grows | look for zeros and tiny entries on the diagonal, the ILUs do not pivot; `-matching 2` (`matching` in the interfaces) with `GEMSLR`, then `-matching 1` |
| Slow setup | `-lr_block_size 8` (`lr_block_size` in the interfaces); a smaller rank; rank 0 for easy problems |
| Too much memory | larger drop tolerances; a smaller rank |
| Preconditioner is not a fixed operator | `0` on line 28, or a flexible outer solver |

- Below `1e-4` the ILUT can switch to a supernodal ILU without a message. It ignores
  `ilu_max_row_nnz` and has its own ordering, so the fill can go up or down. Use
  `-ilu_supernodal never` if the memory of the factors has to be limited.
- `matching` helps many matrices with a bad diagonal and makes a few worse. Read "Column matching" in
  `docs/options.md`, compare the iterations with and without it, and leave it off if the diagonal is
  good.
- After `lr_block_size` check the iterations again. On a few difficult matrices the solver stops
  converging with it.
- Iteration counts change with the number of ranks. Compare runs with the same number.

## Report

Give the options that differ from `inputs`, the number of ranks, and the iterations, residual, fill
and times before and after. Do not call a run converged without its final relative residual.
