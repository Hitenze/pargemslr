# Building ParGeMSLR

Use CMake from the repository root with a separate build directory. The makefiles
of version 1.0 are gone, [Upgrade from 1.0](docs/upgrade.md#build) has the CMake
option for each of their variables.

## Requirements

- CMake 3.18 or newer; bundled hypre requires CMake 3.21 or newer.
- A C++11 compiler and MPI C++ implementation.
- BLAS and LAPACK.
- CUDA Toolkit when `PARGEMSLR_ENABLE_CUDA=ON`.
- ParMETIS is [optional](#parmetis). ParGeMSLR has a built-in graph partitioner.

## CPU Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON \
  -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel
cd build && ctest --output-on-failure
```

- `PARGEMSLR_ENABLE_OPENBLAS` selects OpenBLAS. Without it CMake looks for the
  generic BLAS and LAPACK, on macOS for Accelerate. `-DBLA_VENDOR=<name>` selects
  another library, with the names of CMake's
  [FindBLAS](https://cmake.org/cmake/help/latest/module/FindBLAS.html).
- For a library that is not in a system directory add
  `-DCMAKE_PREFIX_PATH=/path/to/library`.
- `PARGEMSLR_ENABLE_BLAS` uses BLAS in the dense kernels. It is off by default,
  and the setup is then much slower.
- Prefer a single-threaded OpenBLAS, for example `libopenblas-serial-dev` on
  Ubuntu. ParGeMSLR runs one MPI rank per core or its own OpenMP threads.
- `CMAKE_BUILD_TYPE` is `Release` if it is not set.
- To change an option, run `cmake` again with the new value and build. Everything
  that depends on it is compiled again. Use a new build directory for another
  compiler or another copy of a library, because CMake keeps the paths it found.

Enable OpenMP with `-DPARGEMSLR_ENABLE_OPENMP=ON`. For oneAPI MKL:

```bash
cmake -S . -B build-mkl -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DPARGEMSLR_ENABLE_MKL=ON \
  -DPARGEMSLR_ENABLE_BLAS=ON \
  -DPARGEMSLR_ENABLE_OPENMP=ON
```

MKL and OpenBLAS are mutually exclusive. With MKL 2026 ParGeMSLR turns on the reproducible
mode of MKL for the whole program, because all ranks need the same bits in the low-rank
setup. If your program loads ParGeMSLR at run time after it has used MKL, set
`MKL_CBWR=AUTO` in the environment.

### macOS

Leave out `PARGEMSLR_ENABLE_OPENBLAS`, the BLAS and LAPACK are then those of
Accelerate. For OpenMP with the compiler of Apple install `libomp` and add its
path:

```bash
cmake -S . -B build -DPARGEMSLR_ENABLE_BLAS=ON \
  -DPARGEMSLR_ENABLE_OPENMP=ON -DOpenMP_ROOT="$(brew --prefix libomp)"
```

To use the OpenBLAS of Homebrew instead, add its path:

```bash
cmake -S . -B build -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON \
  -DCMAKE_PREFIX_PATH="$(brew --prefix openblas)"
```

This OpenBLAS is multithreaded. `PargemslrInit` and the drivers set it to one thread. In a
program that uses one of the interfaces, set `OPENBLAS_NUM_THREADS=1`.

### ParMETIS

`PARGEMSLR_ENABLE_PARMETIS=ON` replaces the built-in partitioner by METIS and
ParMETIS, for comparison. It needs ParMETIS with 64-bit integers and reals:

```bash
ParGeMSLR/build_parmetis.sh     # download and build ParMETIS 4.0.3 in ParGeMSLR/parmetis
cmake -S . -B build-parmetis -DPARGEMSLR_ENABLE_PARMETIS=ON
```

Set `-DParMETIS_ROOT=/path/to/parmetis` for a copy in another place, an install or
the source directory of a build.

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

`CMAKE_CUDA_ARCHITECTURES` is the architecture of your GPU, for example 86 for an RTX 30 card or 75
for a T4. The library is compiled as C++17 with CUDA 13 and later and as C++11 with older versions,
`PARGEMSLR_CUDA_STANDARD` changes it.

## hypre Interface

The default hypre provider builds the repository's pinned v3.1.0 submodule:

```bash
git submodule update --init ParGeMSLR/external/hypre
cmake -S . -B build-hypre -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_HYPRE=ON
cmake --build build-hypre --parallel
cd build-hypre && ctest -R hypre --output-on-failure
```

The bundled hypre is built without Umpire. Its other options, such as
`HYPRE_ENABLE_UNIFIED_MEMORY` and `HYPRE_ENABLE_GPU_AWARE_MPI`, can be set in the
same command. Add `PARGEMSLR_ENABLE_CUDA=ON` and the CUDA architecture options above
to test host and device execution.

To consume an installed hypre v3 package instead:

```bash
cmake -S . -B build-hypre-system \
  -DPARGEMSLR_ENABLE_HYPRE=ON \
  -DPARGEMSLR_HYPRE_PROVIDER=system \
  -DHYPRE_DIR=/path/to/lib/cmake/HYPRE
```

The system package must be installed with CMake, because the `configure` of hypre
does not write the package files. It must enable MPI. A CUDA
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
| `PARGEMSLR_ENABLE_PARMETIS` | `OFF` | Use METIS/ParMETIS instead of the built-in graph partitioner, for comparison. |
| `PARGEMSLR_ENABLE_HYPRE` | `OFF` | Build the hypre interface. |
| `PARGEMSLR_ENABLE_MFEM` | `OFF` | Build the MFEM interface, needs the hypre interface and `MFEM_DIR`. |
| `PARGEMSLR_ENABLE_PETSC` | `OFF` | Build the PETSc interface, PETSc is found with pkg-config. |
| `PARGEMSLR_ENABLE_TIMING` | `ON` | Collect detailed runtime timing. |
| `PARGEMSLR_ENABLE_DEBUG_CHECKS` | `OFF` | Enable internal debug assertions, including in optimized builds. |
| `PARGEMSLR_ENABLE_DEBUG_MEMORY` | `OFF` | Track allocations; requires debug checks. |
| `PARGEMSLR_BUILD_TESTS` | `BUILD_TESTING` | Build drivers and regression checks. |

Set `BUILD_TESTING=OFF` for a library-only build. Build directories and CMake
generated files are ignored by Git.
