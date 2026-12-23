**ParGeMSLR: A MPI based parallel hierarchical low-rank preconditioner (Version 1.0.0)**

**DEVELOPMENT STATUS**

The `version2.0` branch is under active development. The current stable release remains the v1/main branch until a v2.0 release is tagged.

This branch adds CUDA/cuSPARSE modernization, oneAPI build updates, and standardized CPU/GPU regression tests.

**ParGeMSLR** (Parallel Generalized Multilevel Schur Low-Rank) is a MPI-based C++ library. \n 
This is a distributed-memory Multilevel Low-Rank Preconditioning and Solution package for the solution of large and sparse (non)symmetric linear systems of equations. \n
The Parallel GeMSLR preconditioner is purely algebraic and is based on a multilevel reordering of the original set of equations/variables. 
The reordering is implemented by hierarchically ordering the interface degrees of freedom at each level and several reordering schemes are available. 
At each given level, GeMSLR decouples (via graph partitioning) the solution of the current linear system into one associated with the interior variables and another associated with the interface ones.
The first subproblem is block-diagonal and solved in parallel by applying some form of ILU preconditioning. 
The recursive nature of the preconditioner appears on the second subproblem where the Schur complement linear system is reconditioned by the interface coupling matrix. 
The latter is applied by descending to the next level until the last level is reached. 
In the latter case, the user can choose to use either Block Jacobi acceleration or redundantly solve the problem by (I)LU. 
Low-rank correction terms can be added at each level to further enhance robustness, and these are applied using the Woodbury formula.

![ParGeMSLR](2-levels.png)

For questions/feedback send e-mail to Yousef Saad [saad@umn.edu] or Tianshi Xu [xuxx1180@umn.edu].


**DESCRIPTION OF CONTENTS**

 * INC
   - pargemslr.hpp                     : Global header for ParGeMSLR.

 * SRC
   - utils                             : Utility functions.
      - complex.hpp                    : Complex value for ParGeMSLR.
      - utils.hpp                      : Basic utility functions.
      - parallel.hpp                   : Basic parallel functions.
      - memory.hpp                     : Memory management.
      - protos.hpp                     : Functions from external packages.
      - mmio.hpp                       : Matrix Market helper functions.
      - graph_partition.hpp            : Built-in multilevel graph partitioner (replaces METIS/ParMETIS).
   - vectors                           : Vector functions.
      - vector.hpp                     : Virtual vector classes.
      - int_vector.hpp                 : Integer vector.
      - sequential_vector.hpp          : Sequential real/complex vector.
      - parallel_vector.hpp            : Parallel real/complex vector.
      - vectorops.hpp                  : Vector operations.
   - matrices                          : Matrix functions.
      - matrix.hpp                     : Virtual matrix classes.
      - coo_matrix.hpp                 : COO matrix class.
      - csr_matrix.hpp                 : CSR matrix class.
      - dense_matrix.hpp               : Dense matrix class.
      - parallel_csr_matrix.hpp        : Parallel CSR matrix class.
      - matrixops.hpp                  : Matrix operations.
   - solvers                           : Solvers.
      - solver.hpp                     : Virtual solver classes.
      - fgmres.hpp                     : FlexGMRES solver.
   - preconditioners                   : Preconditioenrs.
      - ilu.hpp                        : Incomplete LU factorization preconditioners.
      - gemslr.hpp                     : Sequential GeMSLR preconditioner.
      - block_jacobi.hpp               : Block Jacobi preconditioners.
      - parallel_gemslr.hpp            : Parallel GeMSLR preconditioenr.

 * TESTS
   - driver_laplacian_gemslr_seq.cpp   : driver for parallel real GeMSLR laplacian tests.
   - driver_laplacian_gemslr_par.cpp   : driver for parallel real GeMSLR laplacian tests.
   - driver_laplacian_gemslrz_seq.cpp  : driver for parallel complex GeMSLR laplacian tests.
   - driver_laplacian_gemslrz_par.cpp  : driver for parallel complex GeMSLR laplacian tests.
   - driver_gen_gemslr_seq.cpp         : driver for parallel real GeMSLR general matrix tests.
   - driver_gen_gemslr_par.cpp         : driver for parallel real GeMSLR general matrix tests.
   - driver_gen_gemslrz_seq.cpp        : driver for parallel complex GeMSLR general matrix tests.
   - driver_gen_gemslrz_par.cpp        : driver for parallel complex GeMSLR general matrix tests.


**INSTALLATION**

 * Package
   1. Edit makefile.in. Set the path of BLAS and LAPACK. Change compile options. ParMETIS is no longer needed: ParGeMSLR has its own graph partitioner (see GRAPH PARTITIONING below). To compare with METIS/ParMETIS, set USING_PARMETIS = 1 and METIS_PATH (please use INT_64 and DOUBLE for ParMETIS by changing IDXTYPEWIDTH and REALTYPEWIDTH in parmetis/metis/include/metis.h from 32 to 64).
   2. Make the library with make command.

 * CMake
   - CMake is available as an alternative, out-of-source build path. See [BUILDING.md](BUILDING.md) for CPU, OpenMP, oneAPI MKL, CUDA, and hypre configurations.
   
 * Tests
   1. Make the library.
   2. For sequential tests, go to folder TESTS/sequential.
   3. For parallel tests, go to folder TESTS/parallel.
   3. Make those tests with make command.

**GRAPH PARTITIONING**

 * ParGeMSLR uses its own multilevel graph partitioner (SRC/utils/graph_partition.cpp) for the k-way partition of each level, the local partition of the B part, and nested dissection. It was written from the published algorithms below; no METIS or ParMETIS source code was used.
 * It covers what ParGeMSLR needs: sequential multilevel recursive bisection and k-way partitioning, parallel multilevel k-way partitioning, and nested dissection with vertex separators.
 * METIS/ParMETIS can still be used for comparison by building with `-DPARGEMSLR_ENABLE_PARMETIS=ON` (CMake) or `USING_PARMETIS = 1` (makefile).
 * We gratefully acknowledge the papers whose algorithms it implements:
   - G. Karypis and V. Kumar, A fast and high quality multilevel scheme for partitioning irregular graphs, SIAM J. Sci. Comput., 20(1):359-392, 1998.
   - G. Karypis and V. Kumar, Multilevel k-way partitioning scheme for irregular graphs, J. Parallel Distrib. Comput., 48(1):96-129, 1998.
   - G. Karypis and V. Kumar, Parallel multilevel k-way partitioning scheme for irregular graphs, Supercomputing 1996; SIAM Review, 41(2):278-300, 1999.
   - G. Karypis and V. Kumar, A coarse-grain parallel formulation of multilevel k-way graph partitioning algorithm, 8th SIAM Conference on Parallel Processing for Scientific Computing, 1997.
   - B. Hendrickson and R. Leland, A multilevel algorithm for partitioning graphs, Supercomputing 1995.
   - C. M. Fiduccia and R. M. Mattheyses, A linear-time heuristic for improving network partitions, 19th Design Automation Conference, 175-181, 1982.
   - L. A. Sanchis, Multiple-way network partitioning, IEEE Trans. Computers, 38(1):62-81, 1989.
   - A. George, Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal., 10(2):345-363, 1973.
   - J. E. Hopcroft and R. M. Karp, An n^{5/2} algorithm for maximum matchings in bipartite graphs, SIAM J. Comput., 2(4):225-231, 1973.
   - A. Pothen and C.-J. Fan, Computing the block triangular form of a sparse matrix, ACM Trans. Math. Softw., 16(4):303-324, 1990.
   - C. Ashcraft and J. W. H. Liu, Applications of the Dulmage-Mendelsohn decomposition and network flow to graph bisection improvement, SIAM J. Matrix Anal. Appl., 19(2):325-354, 1998.
   - C. Ashcraft and J. W. H. Liu, Robust ordering of sparse matrices using multisection, SIAM J. Matrix Anal. Appl., 19(3):816-832, 1998.
   - B. Hendrickson and E. Rothberg, Improving the run time and quality of nested dissection ordering, SIAM J. Sci. Comput., 20(2):468-489, 1998.

**FILL-REDUCING ORDERINGS**

 * The AMD and ND options for the local ILU orderings use our own implementations (SRC/utils/fill_ordering.cpp), written from the papers below; no SuiteSparse, METIS or ParMETIS code was used.
 * ND merges indistinguishable vertices first, splits the compressed graph with the multilevel vertex separators of the partitioner above, and finishes with a minimum degree pass constrained by the dissection tree.
 * References:
   - P. R. Amestoy, T. A. Davis and I. S. Duff, An approximate minimum degree ordering algorithm, SIAM J. Matrix Anal. Appl., 17(4):886-905, 1996.
   - P. R. Amestoy, T. A. Davis and I. S. Duff, Algorithm 837: AMD, an approximate minimum degree ordering algorithm, ACM Trans. Math. Softw., 30(3):381-388, 2004.
   - A. George and J. W. H. Liu, The evolution of the minimum degree ordering algorithm, SIAM Review, 31(1):1-19, 1989.
   - C. Ashcraft, Compressed graphs and the minimum degree algorithm, SIAM J. Sci. Comput., 16(6):1404-1411, 1995.
   - A. George, Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal., 10(2):345-363, 1973.
   - C. Ashcraft and J. W. H. Liu, Robust ordering of sparse matrices using multisection, SIAM J. Matrix Anal. Appl., 19(3):816-832, 1998.

 * The partitioner and the orderings are part of ParGeMSLR and are distributed under its license (LGPL-2.1, see LICENSE). A build with ParMETIS enabled also links METIS/ParMETIS, which come under their own licenses.

**TESTING**

 * From the repository root, run `make smoke-test` to build the CPU library and run deterministic real Laplacian smoke tests.
 * For CMake builds, run `cd <build-dir> && ctest --output-on-failure`.
 * The smoke test builds `USING_CUDA=0 USING_MKL=0` by default, then runs:
   - sequential real Laplacian with `mpirun -np 1`;
   - parallel real Laplacian with `mpirun -np 2`.
 * To include the CUDA smoke path, run `PARGEMSLR_TEST_CUDA=1 CUDA_ARCH=86 CUDA_VERSION=11 make smoke-test`.
 * The smoke test creates temporary Laplacian input files under `/tmp`, checks command exit codes, and verifies the final relative residual against the requested tolerance.

**AI ASSISTANCE STATEMENT**

AI tools may be used to assist with code modernization, review, testing, and documentation. Project contributors are responsible for reviewing, validating, and maintaining all accepted changes.

**LOW-RANK SETUP WITH BLOCKS OF VECTORS**

 * By default the low-rank setup applies EB^{-1}FC^{-1} to one vector at a time. With a block size p > 1 the parallel GeMSLR applies it to p vectors at a time, so the triangular solves run with several right-hand sides. 8 is a good first choice. The computed low-rank space, and so the iteration count, can differ from the default.
 * C++: `ParallelGemslrClass::SetLowRankBlockSize(p)`; parameter array: `PARGEMSLR_IO_LR_BLOCK_SIZE`; command line of the parallel drivers: `-lr_block_size p`. 0 or 1 keeps the default. Levels with too few unknowns use the single-vector code; the sequential GeMSLR ignores the option.
 * TR is a block thick-restart Arnoldi (Krylov-Schur), STD a block Arnoldi without restarts, SUB a subspace iteration with block products. Prefer TR for nonsymmetric problems: STD keeps eigenvalues that did not converge.
 * References:
   - G. W. Stewart, A Krylov-Schur algorithm for large eigenproblems, SIAM J. Matrix Anal. Appl., 23(3):601-614, 2001.
   - Y. Zhou and Y. Saad, Block Krylov-Schur method for large symmetric eigenvalue problems, Numer. Algorithms, 47(4):341-359, 2008.
   - N. Halko, P. G. Martinsson and J. A. Tropp, Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions, SIAM Review, 53(2):217-288, 2011.

**COLUMN MATCHING (LARGE ENTRIES ON THE DIAGONAL)**

 * The ILUs do not pivot, so matrices with zero or tiny diagonal entries (circuits, chemical processes, LP bases) can break them. The parallel GeMSLR, with any global preconditioner option, can first permute the columns of the whole matrix so that the product of the diagonal entries is as large as possible. Off by default.
 * C++: `ParallelGemslrClass::SetMatchingOption(kMatchingNo | kMatchingPermute | kMatchingScale)`; parameter array: `PARGEMSLR_IO_ADVANCED_MATCHING`; command line of the parallel drivers: `-matching 0|1|2`. Try 2 first: it also scales the rows and columns by powers of 2, so that the diagonal is about 1 and no entry is larger than about 1.
 * Zero-diagonal blocks (Stokes, mixed methods, KKT) usually gain a lot with GeMSLR. Keep it off if the diagonal is already good, and use 1 rather than 2 for symmetric positive definite problems with large jumps in the coefficients, where the scaling can cost many iterations. Matrices without a full matching (structurally singular) can get worse, and so can such zero-diagonal blocks with BJ or ESCHUR on more than one process, where GeMSLR is the better choice.
 * Rank 0 computes the matching and needs the pattern and the absolute values of the whole matrix. Not available in CUDA builds, and not used by the sequential GeMSLR.
 * `MaxProductMatchingHost` (SRC/utils/column_matching.cpp) is our own implementation, written from the papers below; no HSL (MC64), SuperLU or SuiteSparse code was used.
 * References:
   - I. S. Duff and J. Koster, On algorithms for permuting large entries to the diagonal of a sparse matrix, SIAM J. Matrix Anal. Appl., 22(4):973-996, 2001.
   - I. S. Duff and J. Koster, The design and use of algorithms for permuting large entries to the diagonal of sparse matrices, SIAM J. Matrix Anal. Appl., 20(4):889-901, 1999.
   - R. Jonker and A. Volgenant, A shortest augmenting path algorithm for dense and sparse linear assignment problems, Computing, 38:325-340, 1987.
   - X. S. Li and J. W. Demmel, SuperLU_DIST: a scalable distributed-memory sparse direct solver for unsymmetric linear systems, ACM Trans. Math. Softw., 29(2):110-140, 2003. (matching on one process before a parallel factorization)

**ILU OPTIONS (SUPERNODAL ILU)**

 * ILUT (for the B blocks and the ILU preconditioner) has two implementations: the row-based ILUT and a supernodal ILU (nested dissection, dense BLAS kernels on supernodes). The supernodal one is much faster at small droptol but does not respect lfil.
 * `IluSupernodalOptionEnum`: `kIluSupernodalAuto` (default), `kIluSupernodalNever`, `kIluSupernodalAlways`.
 * Auto uses the supernodal ILU when droptol < `1e-4`, unless a cheap fill estimate in the given order shows lfil is far too small. An optional second check after the ordering (fallback, off by default) switches to ILUT when `2*lfil+1 < ratio*q`, with q the nonzeros per row of the complete factors (ratio `0.6`, 0 ignores lfil). Modified ILU and an input permutation always use ILUT.
 * C++: `IluClass::SetSupernodalOption/Droptol/FillRatio/Fallback`, `GetSupernodalUsed`; GeMSLR: `SetIluSupernodal...` and `SetBIluSupernodal...`.
 * Parameter array: `PARGEMSLR_IO_ILU_SUPERNODAL_{OPTION,DROPTOL,FILL_RATIO,FALLBACK}_{GLOBAL,LOCAL}`; negative keeps the library default.
 * Input files: optional last line `<DEFAULT|AUTO|NEVER|ALWAYS> <droptol> <ratio> [fallback]`. Command line: `-ilu_supernodal auto|never|always`, `-ilu_supernodal_tol`, `-ilu_supernodal_ratio`, `-ilu_supernodal_fallback 1|0`.
 * Environment: `PARGEMSLR_ILU_SUPERNODAL`, `PARGEMSLR_ILU_SUPERNODAL_TOL`, `PARGEMSLR_ILU_SUPERNODAL_FILL_RATIO`, `PARGEMSLR_ILU_SUPERNODAL_FALLBACK`.
 * Written from the literature: Liu 1986 and 1992; Gilbert, Ng and Peyton 1994; Ashcraft and Grimes 1989; Duff and Reid 1983; Li and Shao 2011. No SuperLU code is used.

**SAMPLE RUNS**

 * Sequential version (Our current sequential version requires mpirun)
 
   - mpirun -np 1 ./driver_gen_gemslr_seq.ex
      - Solve general real matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs".
      - Load matrix from file "matfile_real".
   
   - mpirun -np 1 ./driver_gen_gemslrz_seq.ex
      - Solve general complex matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs".
      - Load matrix from file "matfile_complex".
      
   - mpirun -np 1 ./driver_laplacian_gemslr_seq.ex -fromfile inputs_user
      - Solve real Laplacian matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs_user".
      - Load matrix from file "lapfile_real".
   
   - mpirun -np 1 ./driver_laplacian_gemslrz_seq.ex -fromfile inputs_user -outfile out.log
      - Solve compplex Laplacian matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs_user", write output to "out.log"
      - Load matrix from file "lapfile_complex".
   
 * Parallel version
   
   - mpirun -np 2 ./driver_gen_gemslr_par.ex
      - Solve general real matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs".
      - Load matrix from file "matfile_real".
   
   - mpirun -np 2 ./driver_gen_gemslrz_par.ex
      - Solve general complex matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs".
      - Load matrix from file "matfile_complex".
      
   - mpirun -np 2 ./driver_laplacian_gemslr_par.ex -fromfile inputs_user
      - Solve real Laplacian matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs_user".
      - Load matrix from file "lapfile_real".
   
   - mpirun -np 2 ./driver_laplacian_gemslrz_par.ex -fromfile -outfile out.log
      - Solve compplex Laplacian matrix with GeMSLR.
      - Read solver/preconditioner settings from file "inputs", write output to "out.log"
      - Load matrix from file "lapfile_complex".
