# Getting started

This page builds the library, solves a problem with a driver and explains its output. Then it
changes the options and solves a matrix from a file.

<!--@include: ../../../../README.md#installation-->

### Test the build

```bash
cd build && ctest --output-on-failure
```

The tests use up to 4 ranks and take a few minutes.

## Solve a first problem

The build has a driver for convection-diffusion problems on a grid. It reads the problems and the
options from files in the current directory:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex
```

<!-- output: 1e-6 -->
```text
Running test number 1
	Solving Laplacian 32 32 32 0.010000 -0.010000 0.000000 0.000000
...
Solution info:
	Number of iterations: 6
	Final rel res: 7.62067034597571720e-07
```

`lapfile_real` has three problems, all with 32 × 32 × 32 = 32768 unknowns. The second and the third
have a shift, which makes them indefinite and harder to solve. `inputs` has the options, one per
line.

The driver prints a table of the GeMSLR levels, every FGMRES iteration, the solution info and
timings. The first things to look at are

- `Number of iterations` and `Final rel res`: FGMRES stops when the relative residual is below the
  tolerance, here `1e-6`.
- `Preconditioner fill level`: the size of the preconditioner divided by that of the matrix.
- `Time info`: the times of the setup and the solve.

## Change the options

Some options have a command-line flag, for example the tolerance of FGMRES:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex -tol 1e-10 \
  | grep "Number of iterations"
```

<!-- output -->
```text
	Number of iterations: 10
	Number of iterations: 26
	Number of iterations: 38
```

All others are in the `inputs` file. Copy the file and change the copy. Line 16 has the drop
tolerances of the ILU factorizations, and smaller ones give a more accurate preconditioner with more
fill:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
sed '16s/1e-03/1e-04/g' inputs > my_inputs
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex \
  -fromfile my_inputs -tol 1e-10 | grep "Number of iterations"
```

<!-- output -->
```text
	Number of iterations: 6
	Number of iterations: 11
	Number of iterations: 19
```

[Options](/guide/options/) lists all options and says which ones to try first.

## Solve your own matrix

Matrices are read in the Matrix Market format. Write a problem file with the path of the matrix and
start the driver for general matrices:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
cat > my_matfile <<EOF
1
Matrices/gr_30_30.mtx
0 .
EOF
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_gen_gemslr_par.ex -matfile my_matfile
```

<!-- output -->
```text
Solution info:
	Number of iterations: 2
```

`0 .` lets the driver make a right-hand side. [Usage](/guide/usage/#solve-your-own-matrix) explains
the file and the other options of the drivers.

## Next steps

- [Usage](/guide/usage/#calling-the-library-from-c) has a C++ program with its `CMakeLists.txt`.
- [Interfaces](/interfaces/) shows ParGeMSLR as a preconditioner in C, hypre, MFEM and PETSc
  programs.
- [Methods](/methods/) explains the preconditioners.
