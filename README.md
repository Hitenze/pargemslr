# ParGeMSLR

[![C++11](https://img.shields.io/badge/C%2B%2B-11-00599C?logo=cplusplus&logoColor=white)](BUILDING.md#requirements)
[![MPI](https://img.shields.io/badge/MPI-required-3A6EA5)](BUILDING.md#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white)](BUILDING.md#cuda-build)
[![LGPL-2.1](https://img.shields.io/badge/License-LGPL--2.1-218739)](LICENSE)
[![Paper](https://img.shields.io/badge/DOI-10.1016%2Fj.parco.2022.102956-B85C00)](https://doi.org/10.1016/j.parco.2022.102956)

ParGeMSLR solves large sparse linear systems on distributed-memory computers with
flexible GMRES and multilevel Schur complement low-rank (GeMSLR) preconditioners.
It only needs the matrix, real or complex, symmetric or nonsymmetric, and it can also
precondition the solvers of hypre, MFEM and PETSc.

Generative AI was used in developing version 2.0. For the version described in the paper, written
without generative AI, see [version 1.0.0](https://github.com/Hitenze/pargemslr/releases/tag/v1.0.0).

[Usage](docs/usage.md) · [Options](docs/options.md) · [Methods](docs/methods.md) · [Interfaces](ParGeMSLR/INTERFACES/README.md) · [Building](BUILDING.md) · [Tests](ParGeMSLR/TESTS/README.md) · [Related papers](#related-papers)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gemslr-dark.svg">
  <img alt="Two levels of GeMSLR: a forward sweep to the lower level, a solve with C and a low-rank correction, and a backward sweep" src="docs/figures/gemslr-light.svg">
</picture>

<!-- #region installation -->
## Installation

You need a C++11 compiler, MPI, CMake 3.18+ and OpenBLAS. On Ubuntu:

```bash
sudo apt install g++ cmake libopenmpi-dev openmpi-bin libopenblas-serial-dev
```

```bash
git clone https://github.com/Hitenze/pargemslr.git
cd pargemslr
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPARGEMSLR_ENABLE_OPENBLAS=ON -DPARGEMSLR_ENABLE_BLAS=ON
cmake --build build --parallel
```

[Building](BUILDING.md) covers MKL, OpenMP, CUDA and macOS. If you have used version 1.0 with its
makefiles, read [Upgrade from 1.0](docs/upgrade.md).
<!-- #endregion installation -->

## Example

Solve three convection-diffusion problems on a 32 × 32 × 32 grid with two MPI ranks:

<!-- run -->
```bash
cd ParGeMSLR/TESTS/parallel
mpirun -np 2 ../../../build/ParGeMSLR/TESTS/parallel/driver_laplacian_gemslr_par.ex
```

The driver reads the problems from `lapfile_real` and the [options](docs/options.md)
from `inputs`. For the first problem it prints, among other things:

<!-- output: 1e-6 -->
```text
Solution info:
	Number of iterations: 6
	Final rel res: 7.62067034597571720e-07
```

[Usage](docs/usage.md) shows how to solve your own matrix and how to call the library
from C++.

<!-- #region citation -->
## Citation

If you use ParGeMSLR in your work, please cite

```bibtex
@article{pargemslr,
  title   = {{parGeMSLR}: A parallel multilevel {Schur} complement low-rank
             preconditioning and solution package for general sparse matrices},
  author  = {Xu, Tianshi and Kalantzis, Vassilis and Li, Ruipeng and Xi, Yuanzhe
             and Dillon, Geoffrey and Saad, Yousef},
  journal = {Parallel Computing},
  volume  = {113},
  pages   = {102956},
  year    = {2022},
  doi     = {10.1016/j.parco.2022.102956}
}
```
<!-- #endregion citation -->

## Related papers

**GeMSLR**

- T. Xu, V. Kalantzis, R. Li, Y. Xi, G. Dillon and Y. Saad, [parGeMSLR: A parallel multilevel Schur complement low-rank preconditioning and solution package for general sparse matrices](https://doi.org/10.1016/j.parco.2022.102956), Parallel Computing, 113, 102956, 2022.
- G. Dillon, V. Kalantzis, Y. Xi and Y. Saad, A hierarchical low rank Schur complement preconditioner for indefinite linear systems, SIAM J. Sci. Comput., 40(4):A2234-A2252, 2018.

**Graph partitioning and orderings**

ParGeMSLR has its own multilevel graph partitioner, AMD and nested dissection. They follow
the papers below, and we gratefully acknowledge their authors.

- G. Karypis and V. Kumar, A fast and high quality multilevel scheme for partitioning irregular graphs, SIAM J. Sci. Comput., 20(1):359-392, 1998.
- G. Karypis and V. Kumar, Multilevel k-way partitioning scheme for irregular graphs, J. Parallel Distrib. Comput., 48(1):96-129, 1998.
- G. Karypis and V. Kumar, Parallel multilevel k-way partitioning scheme for irregular graphs, Supercomputing 1996; SIAM Review, 41(2):278-300, 1999.
- G. Karypis and V. Kumar, A coarse-grain parallel formulation of multilevel k-way graph partitioning algorithm, 8th SIAM Conference on Parallel Processing for Scientific Computing, 1997.
- B. Hendrickson and R. Leland, A multilevel algorithm for partitioning graphs, Supercomputing 1995.
- C. M. Fiduccia and R. M. Mattheyses, A linear-time heuristic for improving network partitions, 19th Design Automation Conference, 175-181, 1982.
- L. A. Sanchis, Multiple-way network partitioning, IEEE Trans. Computers, 38(1):62-81, 1989.
- J. E. Hopcroft and R. M. Karp, An n<sup>5/2</sup> algorithm for maximum matchings in bipartite graphs, SIAM J. Comput., 2(4):225-231, 1973.
- A. Pothen and C.-J. Fan, Computing the block triangular form of a sparse matrix, ACM Trans. Math. Softw., 16(4):303-324, 1990.
- C. Ashcraft and J. W. H. Liu, Applications of the Dulmage-Mendelsohn decomposition and network flow to graph bisection improvement, SIAM J. Matrix Anal. Appl., 19(2):325-354, 1998.
- A. George, Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal., 10(2):345-363, 1973.
- B. Hendrickson and E. Rothberg, Improving the run time and quality of nested dissection ordering, SIAM J. Sci. Comput., 20(2):468-489, 1998.
- C. Ashcraft and J. W. H. Liu, Robust ordering of sparse matrices using multisection, SIAM J. Matrix Anal. Appl., 19(3):816-832, 1998.
- P. R. Amestoy, T. A. Davis and I. S. Duff, An approximate minimum degree ordering algorithm, SIAM J. Matrix Anal. Appl., 17(4):886-905, 1996.
- P. R. Amestoy, T. A. Davis and I. S. Duff, Algorithm 837: AMD, an approximate minimum degree ordering algorithm, ACM Trans. Math. Softw., 30(3):381-388, 2004.
- A. George and J. W. H. Liu, The evolution of the minimum degree ordering algorithm, SIAM Review, 31(1):1-19, 1989.
- C. Ashcraft, Compressed graphs and the minimum degree algorithm, SIAM J. Sci. Comput., 16(6):1404-1411, 1995.

[Methods](docs/methods.md) has the papers behind the ILU factorizations and the low-rank
correction.

<!-- #region contact -->
## Contact

Questions and feedback are welcome: Yousef Saad (saad@umn.edu) and Tianshi Xu
(tianshi.xu@uky.edu).
<!-- #endregion contact -->

## License

ParGeMSLR is distributed under the [LGPL-2.1](LICENSE). Some ILU routines come from hypre,
see [HYPRE_LICENSE](HYPRE_LICENSE). A build with ParMETIS, which is optional, also links
METIS and ParMETIS under their own licenses.
