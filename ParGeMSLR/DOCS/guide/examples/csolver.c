#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "pargemslr_c.h"

/* Tridiagonal matrix with the stencil (-1, 2.5, -1), distributed by rows.
 * Richardson iteration x <- x + M^{-1}(b - A x), b = (1,...,1). */
int main(int argc, char **argv)
{
   int np, me, i, k, err;

   MPI_Init(&argc, &argv);
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &me);

   const long int n = 1000, first = n * me / np, last = n * (me + 1) / np;
   const int      m = (int)(last - first);
   int           *di = malloc((m + 1) * sizeof(int)), *dj = malloc(3 * m * sizeof(int));
   int           *oi = malloc((m + 1) * sizeof(int)), oj[2], nd = 0, no = 0;
   double        *da = malloc(3 * m * sizeof(double)), oa[2];
   long int       map[2];

   /* diagonal block with local column numbers, other columns through map */
   di[0] = oi[0] = 0;
   for(i = 0 ; i < m ; i ++)
   {
      if(i > 0)               { dj[nd] = i - 1; da[nd++] = -1.0; }
      else if(first > 0)      { map[no] = first - 1; oj[no] = no; oa[no] = -1.0; no ++; }
      dj[nd] = i; da[nd++] = 2.5;
      if(i < m - 1)           { dj[nd] = i + 1; da[nd++] = -1.0; }
      else if(last < n)       { map[no] = last; oj[no] = no; oa[no] = -1.0; no ++; }
      di[i+1] = nd;
      oi[i+1] = no;
   }

   PargemslrMatrix A = { MPI_COMM_WORLD, n, first, m, di, dj, da, no, oi, oj, oa, map,
                         PARGEMSLR_C_HOST };
   PargemslrSolver solver;
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
   PargemslrSolverSetOption(solver, "global_precond", "GEMSLR");
   PargemslrSolverSetOption(solver, "use_global_partition", "1");
   PargemslrSolverSetOption(solver, "lr_rank1", "8");
   err = PargemslrSolverSetup(solver, &A);
   if(err != PARGEMSLR_C_SUCCESS)
   {
      printf("%s\n", PargemslrSolverGetErrorMessage(solver));
      MPI_Abort(MPI_COMM_WORLD, err);
   }

   double *x = calloc(m + 2, sizeof(double)) , *r = malloc(m * sizeof(double));
   double *z = malloc(m * sizeof(double)), norm;
   x ++;                                     /* x[-1] and x[m] are the neighbors */
   for(k = 0 ; ; k ++)
   {
      int    left = me > 0 ? me - 1 : MPI_PROC_NULL, right = me < np - 1 ? me + 1 : MPI_PROC_NULL;
      double sum = 0.0;
      MPI_Sendrecv(x, 1, MPI_DOUBLE, left, 0, x + m, 1, MPI_DOUBLE, right, 0,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      MPI_Sendrecv(x + m - 1, 1, MPI_DOUBLE, right, 1, x - 1, 1, MPI_DOUBLE, left, 1,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      for(i = 0 ; i < m ; i ++)
      {
         r[i] = 1.0 - (2.5 * x[i] - x[i-1] - x[i+1]);
         sum += r[i] * r[i];
      }
      MPI_Allreduce(&sum, &norm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      norm = sqrt(norm / n);
      if(norm <= 1e-10 || k == 50) { break; }
      if(PargemslrSolverApply(solver, r, z, PARGEMSLR_C_HOST)) { MPI_Abort(MPI_COMM_WORLD, 1); }
      for(i = 0 ; i < m ; i ++) { x[i] += z[i]; }
   }
   if(me == 0) { printf("%d steps, relative residual %.1e\n", k, norm); }

   PargemslrSolverDestroy(&solver);
   free(di); free(dj); free(oi); free(da);
   free(x - 1); free(r); free(z);
   MPI_Finalize();
   return 0;
}
