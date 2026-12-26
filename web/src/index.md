---
layout: home
title: Parallel multilevel preconditioners for sparse linear systems
hero:
  name: ParGeMSLR
  text: Parallel multilevel preconditioners for sparse linear systems
  tagline: Flexible GMRES and multilevel Schur complement low-rank preconditioners for large sparse matrices on distributed-memory computers, in C++ with interfaces to C, hypre, MFEM and PETSc.
  image:
    src: /logo.svg
    alt: Nested levels of a partitioned matrix
  actions:
    - theme: brand
      text: Get started
      link: /guide/getting-started/
    - theme: alt
      text: Methods
      link: /methods/
    - theme: alt
      text: Options
      link: /guide/options/
features:
  - title: GeMSLR
    details: A multilevel partition reduces the matrix to smaller and smaller interface problems. Low-rank corrections help with indefinite matrices.
    link: /methods/gemslr/
  - title: ILU factorizations
    details: ILUT, ILU with levels of fill, and a supernodal ILU with BLAS 3 for small drop tolerances.
    link: /methods/ilu/
  - title: Partitioning and orderings
    details: A parallel k-way partitioner, vertex separators, nested dissection, AMD, RCM and column matching.
    link: /methods/partitioning/
  - title: Interfaces
    details: Use it from C++ or C, or as a preconditioner in hypre, MFEM and PETSc programs.
    link: /interfaces/
---

## At a glance

ParGeMSLR solves $Ax = b$ with a real or complex, symmetric or nonsymmetric sparse matrix. It only
needs the matrix, no grid or other information about the problem.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/gemslr-dark.svg">
  <img alt="Two levels of GeMSLR: a forward sweep to the lower level, a solve with C and a low-rank correction, and a backward sweep" src="../../docs/figures/gemslr-light.svg">
</picture>

A solve goes through the levels as in the figure: it eliminates the interior unknowns of the
subdomains, solves a smaller problem for the interface unknowns with a low-rank correction, and
recovers the interior unknowns.

Build it and solve three test problems:

```bash
git clone https://github.com/Hitenze/pargemslr.git
cd pargemslr
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel
cd ParGeMSLR/TESTS/parallel
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex
```

[Getting started](/guide/getting-started/) has the requirements and the next steps.

<!--@include: ../../README.md#citation-->

<!--@include: ../../README.md#contact-->
