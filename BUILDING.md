# Building ParGeMSLR

Use CMake from the repository root with a separate build directory. The
[makefiles](#makefiles) are also supported.

## Requirements

- CMake 3.18 or newer; bundled hypre requires CMake 3.21 or newer.
- A C++11 compiler and MPI C++ implementation.
- BLAS and LAPACK.
- CUDA Toolkit when `PARGEMSLR_ENABLE_CUDA=ON`.
- ParMETIS is not required. ParGeMSLR has a built-in graph partitioner. Only
  `PARGEMSLR_ENABLE_PARMETIS=ON` (for comparison runs) needs a 64-bit-index
  ParMETIS build; if it is not under `ParGeMSLR/parmetis`, pass its prefix with
  `-DParMETIS_ROOT=/path/to/parmetis`.

## CPU Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON \
  -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel
cd build && ctest --output-on-failure
```

- `PARGEMSLR_ENABLE_OPENBLAS` selects OpenBLAS. Without it CMake looks for the
  generic BLAS and LAPACK.
- `PARGEMSLR_ENABLE_BLAS` uses BLAS in the dense kernels. It is off by default,
  and the setup is then much slower.
- Prefer a single-threaded OpenBLAS, for example `libopenblas-serial-dev` on
  Ubuntu. ParGeMSLR runs one MPI rank per core or its own OpenMP threads.
- Set `CMAKE_BUILD_TYPE`. It has no default, and an empty one gives a build
  without optimization.

Enable OpenMP with `-DPARGEMSLR_ENABLE_OPENMP=ON`. For oneAPI MKL:

```bash
cmake -S . -B build-mkl -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DPARGEMSLR_ENABLE_MKL=ON \
  -DPARGEMSLR_ENABLE_BLAS=ON \
  -DPARGEMSLR_ENABLE_OPENMP=ON
```

MKL and OpenBLAS are mutually exclusive.

## CUDA Build

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel
cd build-cuda && ctest --output-on-failure
```

For a versioned toolkit installation, also set `CMAKE_CUDA_COMPILER` and
`CUDAToolkit_ROOT`, for example `/usr/local/cuda-12.8/bin/nvcc` and
`/usr/local/cuda-12.8`.

## hypre Interface

The default hypre provider builds the repository's pinned v3.1.0 submodule:

```bash
git submodule update --init ParGeMSLR/external/hypre
cmake -S . -B build-hypre -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_HYPRE=ON
cmake --build build-hypre --parallel
cd build-hypre && ctest -R hypre --output-on-failure
```

Bundled CUDA hypre follows the existing `buildhypre.sh` baseline and disables
Umpire. Add `PARGEMSLR_ENABLE_CUDA=ON` and the CUDA architecture options above
to test host and device execution.

To consume an installed hypre v3 package instead:

```bash
cmake -S . -B build-hypre-system \
  -DPARGEMSLR_ENABLE_HYPRE=ON \
  -DPARGEMSLR_HYPRE_PROVIDER=system \
  -DHYPRE_DIR=/path/to/lib/cmake/HYPRE
```

The system package must provide `HYPRE::HYPRE` and enable MPI. A CUDA
ParGeMSLR build also requires a CUDA-enabled hypre package. Long-double and
complex-scalar hypre builds are not supported.

## MFEM and PETSc Interfaces

See [`ParGeMSLR/INTERFACES/README.md`](ParGeMSLR/INTERFACES/README.md) for the
MFEM (`PARGEMSLR_ENABLE_MFEM`) and PETSc (`PARGEMSLR_ENABLE_PETSC`) interfaces,
their options and the install.

## Common Options

| Option | Default | Purpose |
| --- | --- | --- |
| `PARGEMSLR_ENABLE_OPENBLAS` | `OFF` | Use OpenBLAS for BLAS and LAPACK. |
| `PARGEMSLR_ENABLE_MKL` | `OFF` | Use oneAPI MKL for BLAS and LAPACK. |
| `PARGEMSLR_ENABLE_BLAS` | `OFF` | Use BLAS in the dense kernels. |
| `PARGEMSLR_ENABLE_OPENMP` | `OFF` | Enable OpenMP. |
| `PARGEMSLR_ENABLE_CUDA` | `OFF` | Enable CUDA. |
| `PARGEMSLR_ENABLE_PARMETIS` | `OFF` | Use METIS/ParMETIS instead of the built-in graph partitioner, for comparison. Needs `ParMETIS_ROOT`. |
| `PARGEMSLR_ENABLE_HYPRE` | `OFF` | Build the hypre interface. |
| `PARGEMSLR_ENABLE_MFEM` | `OFF` | Build the MFEM interface, needs the hypre interface and `MFEM_DIR`. |
| `PARGEMSLR_ENABLE_PETSC` | `OFF` | Build the PETSc interface, PETSc is found with pkg-config. |
| `PARGEMSLR_ENABLE_TIMING` | `ON` | Collect detailed runtime timing. |
| `PARGEMSLR_ENABLE_DEBUG_CHECKS` | `OFF` | Enable internal debug assertions, including in optimized builds. |
| `PARGEMSLR_ENABLE_DEBUG_MEMORY` | `OFF` | Track allocations; requires debug checks. |
| `PARGEMSLR_BUILD_TESTS` | `BUILD_TESTING` | Build drivers and regression checks. |

Set `BUILD_TESTING=OFF` for a library-only build. Build directories and CMake
generated files are ignored by Git.

## Makefiles

`ParGeMSLR/makefile.in` has the compilers, the BLAS and LAPACK paths and the
options. Edit it or set the options on the command line, with the same values
for the library and the drivers:

```bash
cd ParGeMSLR
make -j USING_OPENBLAS=1 USING_BLAS=1 DEBUG_MODE=0
cd TESTS/parallel
make USING_OPENBLAS=1 USING_BLAS=1 DEBUG_MODE=0
mpirun -np 2 ./driver_gen_gemslr_par.ex
```

`DEBUG_MODE` is 1 by default, with slow checks of the memory and the arguments.
The other options are `USING_MKL`, `USING_OPENMP`, `USING_CUDA` and
`USING_PARMETIS`. For the hypre interface see
[`TESTS/hypre/README`](ParGeMSLR/TESTS/hypre/README).

`METIS_PATH` is only used with `USING_PARMETIS=1`. `./build.sh` downloads and
builds ParMETIS, then builds the library with it. Give the drivers
`USING_PARMETIS=1` too.
