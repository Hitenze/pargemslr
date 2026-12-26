# C interface

`pargemslr_c.h` is a C interface to the parallel GeMSLR preconditioner. The hypre, MFEM and PETSc
interfaces are built on it, and it can be used directly from a program with its own matrices and
Krylov solver.

## A complete example

This program solves the Poisson equation on a square with the iteration
$x \leftarrow x + M^{-1} (b - A x)$. Each rank has a block of consecutive grid lines.

<!-- file: richardson/richardson.c -->
```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "pargemslr_c.h"

int main(int argc, char **argv)
{
   int n = 200, np, rank, i, j, k;
   MPI_Init(&argc, &argv);
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);

   /* the grid lines first, ..., last-1 of an n x n grid are on this rank */
   int first = n * rank / np, last = n * (rank+1) / np, nrow = n * (last-first);
   int prev = rank > 0 ? rank-1 : MPI_PROC_NULL, next = rank < np-1 ? rank+1 : MPI_PROC_NULL;

   /* off-diagonal columns: the line before the first one, then the line after the last one */
   int       offd_prev = 0, offd_next = rank > 0 ? n : 0, ncol_offd = offd_next + (rank < np-1 ? n : 0);
   long int *map = malloc((2*n) * sizeof(long int));
   int      *di = malloc((nrow+1) * sizeof(int)), *dj = malloc(5*nrow * sizeof(int));
   int      *oi = malloc((nrow+1) * sizeof(int)), *oj = malloc(2*nrow * sizeof(int));
   double   *da = malloc(5*nrow * sizeof(double)), *oa = malloc(2*nrow * sizeof(double));
   for(i = 0 ; i < n ; i ++)
   {
      if(rank > 0)    { map[offd_prev+i] = (long int)(first-1) * n + i; }
      if(rank < np-1) { map[offd_next+i] = (long int)last * n + i; }
   }
   di[0] = oi[0] = 0;
   for(k = 0 ; k < nrow ; k ++)
   {
      int nd = di[k], no = oi[k], line = k / n;
      i = k % n;
      dj[nd] = k; da[nd++] = 4.0;
      if(i > 0)   { dj[nd] = k-1; da[nd++] = -1.0; }
      if(i < n-1) { dj[nd] = k+1; da[nd++] = -1.0; }
      if(line > 0)                 { dj[nd] = k-n; da[nd++] = -1.0; }
      else if(rank > 0)            { oj[no] = offd_prev+i; oa[no++] = -1.0; }
      if(line < last-first-1)      { dj[nd] = k+n; da[nd++] = -1.0; }
      else if(rank < np-1)         { oj[no] = offd_next+i; oa[no++] = -1.0; }
      di[k+1] = nd;
      oi[k+1] = no;
   }

   PargemslrMatrix A = {MPI_COMM_WORLD, (long int)n*n, (long int)first*n, nrow,
                        di, dj, da, ncol_offd, oi, oj, oa, map, PARGEMSLR_C_HOST};
   PargemslrSolver solver;
   PargemslrInfo   info;
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
   PargemslrSolverSetOption(solver, "global_precond", "GEMSLR");
   PargemslrSolverSetOption(solver, "use_global_partition", "1");
   PargemslrSolverSetOption(solver, "ncomp_global", "16");
   PargemslrSolverSetOption(solver, "ilu_droptol", "1e-5");
   if(PargemslrSolverSetup(solver, &A))
   {
      fprintf(stderr, "rank %d: %s\n", rank, PargemslrSolverGetErrorMessage(solver));
      MPI_Abort(MPI_COMM_WORLD, 1);
   }
   PargemslrSolverGetInfo(solver, &info);
   if(rank == 0)
   {
      printf("fill %.2f\n", (double)(info.nnz_ilu + info.nnz_lowrank) / info.nnz_matrix);
   }

   double *x = calloc(nrow, sizeof(double)), *r = malloc(nrow * sizeof(double));
   double *z = malloc(nrow * sizeof(double)), *halo = malloc((2*n) * sizeof(double));
   double  norm0 = 0.0;
   for(int it = 0 ; it <= 50 ; it ++)
   {
      /* r = b - A*x with b = 1 */
      double local = 0.0, norm;
      MPI_Sendrecv(x + (nrow > 0 ? nrow-n : 0), n, MPI_DOUBLE, next, 0,
                   halo + offd_prev, n, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      MPI_Sendrecv(x, n, MPI_DOUBLE, prev, 1,
                   halo + offd_next, n, MPI_DOUBLE, next, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      for(k = 0 ; k < nrow ; k ++)
      {
         r[k] = 1.0;
         for(j = di[k] ; j < di[k+1] ; j ++) { r[k] -= da[j] * x[dj[j]]; }
         for(j = oi[k] ; j < oi[k+1] ; j ++) { r[k] -= oa[j] * halo[oj[j]]; }
         local += r[k] * r[k];
      }
      MPI_Allreduce(&local, &norm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      norm = sqrt(norm);
      if(it == 0) { norm0 = norm; }
      if(norm <= 1e-8 * norm0 || it == 50)
      {
         if(rank == 0) { printf("%d iterations, relative residual %.2e\n", it, norm / norm0); }
         break;
      }
      if(PargemslrSolverApply(solver, r, z, PARGEMSLR_C_HOST)) { MPI_Abort(MPI_COMM_WORLD, 1); }
      for(k = 0 ; k < nrow ; k ++) { x[k] += z[k]; }
   }

   PargemslrSolverDestroy(&solver);
   free(map); free(di); free(dj); free(da); free(oi); free(oj); free(oa);
   free(x); free(r); free(z); free(halo);
   MPI_Finalize();
   return 0;
}
```

Install the library, write a `CMakeLists.txt` next to the program, and build it:

<!-- file: richardson/CMakeLists.txt -->
```cmake
cmake_minimum_required(VERSION 3.18)
project(richardson C CXX)
find_package(ParGeMSLR REQUIRED)
find_package(MPI REQUIRED COMPONENTS C)
add_executable(richardson richardson.c)
target_link_libraries(richardson PRIVATE ParGeMSLR::pargemslr MPI::MPI_C m)
set_target_properties(richardson PROPERTIES LINKER_LANGUAGE CXX)
```

<!-- run: parent -->
```bash
cmake --install pargemslr/build --prefix "$PWD/install"
cmake -S richardson -B richardson/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build richardson/build
mpirun -np 4 richardson/build/richardson
```

<!-- output: 1e-8 -->
```text
fill 6.38
4 iterations, relative residual 7.24e-09
```

The drop tolerance is small because this iteration needs an accurate preconditioner. With a flexible
Krylov solver `1e-3` is a good start.

## The matrix

`PargemslrMatrix` describes the local rows of a square matrix. The rows are split into contiguous
blocks, one per rank, and the columns have the same partition. The columns of the block that belongs
to the rank are in the *diagonal* part, with local indices. All others are in the *off-diagonal*
part, where column `j` is the global column `offd_map[j]`.

<!-- api: INC/pargemslr_c.h -->
```c
typedef struct
{
   MPI_Comm    comm;
   long int    nrow_global;
   long int    row_start;
   int         nrow_local;
   const int  *diag_i;
   const int  *diag_j;
   const void *diag_a;
   int         ncol_offd;
   const int  *offd_i;
   const int  *offd_j;
   const void *offd_a;
   const long int *offd_map;   /* always on the host */
   PargemslrLocation location; /* of the other arrays */
} PargemslrMatrix;
```

Both parts are in CSR format with indices from 0. The columns of a row can have any order, without
duplicates. A rank can have no rows. The setup copies the matrix, so the arrays can be freed or
changed after it. This is the format of `hypre_ParCSRMatrix` and of the PETSc type `MATMPIAIJ`.

`PargemslrSolverCreate` takes the scalar type of `diag_a`, `offd_a` and the vectors:

| Type | C type of the arrays |
|---|---|
| `PARGEMSLR_C_FLOAT` | `float` |
| `PARGEMSLR_C_DOUBLE` | `double` |
| `PARGEMSLR_C_COMPLEX_FLOAT` | `float complex` |
| `PARGEMSLR_C_COMPLEX_DOUBLE` | `double complex` |

## Functions

<!-- api: INC/pargemslr_c.h -->
```c
int PargemslrSolverCreate(PargemslrScalarType type, PargemslrSolver *solver);
int PargemslrSolverDestroy(PargemslrSolver *solver);
int PargemslrSolverSetOption(PargemslrSolver solver, const char *name, const char *value);
int PargemslrSolverGetOption(PargemslrSolver solver, const char *name, char *value, size_t length);
int PargemslrSolverSetOptionsFromFile(PargemslrSolver solver, const char *filename);
int PargemslrSolverSetup(PargemslrSolver solver, const PargemslrMatrix *matrix);
int PargemslrSolverReset(PargemslrSolver solver);
int PargemslrSolverApply(PargemslrSolver solver, const void *b, void *x, PargemslrLocation location);
int PargemslrSolverGetInfo(PargemslrSolver solver, PargemslrInfo *info);
const char* PargemslrSolverGetErrorMessage(PargemslrSolver solver);
```

- `PargemslrSolverSetup`, `Apply`, `Reset` and `Destroy` are collective on the communicator of the
  matrix. The other functions of this list are local. Set the same options on all ranks.
- `PargemslrSolverSetup` can be called again with another matrix. `PargemslrSolverReset` frees the
  preconditioner and keeps the options.
- `PargemslrSolverApply` computes $x = M^{-1} b$. `b` and `x` can be the same array in host memory.
- `PargemslrSolverDestroy` must be called before `MPI_Finalize`.

<!-- api: INC/pargemslr_c.h -->
```c
int PargemslrLibraryInit(MPI_Comm comm, int nthreads);
int PargemslrLibraryFinalize(void);
int PargemslrOptionGetCount(void);
int PargemslrOptionGetDescription(int index, const char **name, const char **values, const char **help);
```

`PargemslrLibraryInit` is optional. It sets the number of OpenMP and BLAS threads of the process and
selects a GPU in CUDA builds. Call it on all ranks of `comm`, and `PargemslrLibraryFinalize` on the same
ranks before `MPI_Finalize`. `PargemslrOptionGetDescription` gives the name, the accepted values
and a help text of each option, so a program can list them or define its own command-line options
from them. The names and defaults are in [Options](/guide/options/#list-of-options).

## Errors

All functions return `PARGEMSLR_C_SUCCESS` or one of these codes. `PargemslrSolverGetErrorMessage`
describes the last error of a solver.

| Code | Meaning |
|---|---|
| `PARGEMSLR_C_ERR_ARGUMENT` | invalid argument |
| `PARGEMSLR_C_ERR_OPTION` | unknown option or invalid value, or different options on the ranks |
| `PARGEMSLR_C_ERR_FILE` | the option file cannot be read |
| `PARGEMSLR_C_ERR_MATRIX` | invalid matrix: duplicate entries, an empty row, Inf or NaN, or a wrong partition |
| `PARGEMSLR_C_ERR_ORDER` | apply before a successful setup |
| `PARGEMSLR_C_ERR_SETUP` | the setup failed |
| `PARGEMSLR_C_ERR_NUMERICAL` | the preconditioner has Inf or NaN |
| `PARGEMSLR_C_ERR_MEMORY` | out of memory |

The setup returns the same code on every rank. After `PARGEMSLR_C_ERR_NUMERICAL` try the option
[`matching`](/methods/matching/).
