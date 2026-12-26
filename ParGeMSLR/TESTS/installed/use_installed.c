/* A C program that knows only the installed package: a tridiagonal system on all ranks, where the ILU is exact. */
#include "pargemslr_c.h"
#include <math.h>
#include <stdio.h>

#define N 50

int main(int argc, char **argv)
{
   int np, me, i, nnz = 0, bad = 0, err;
   int diag_i[N + 1] = {0}, diag_j[3 * N], offd_i[N + 1] = {0};
   double diag_a[3 * N], b[N], x[N], value;
   PargemslrMatrix A = {0};
   PargemslrSolver solver;

   MPI_Init(&argc, &argv);
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &me);

   /* the ranks are not coupled, x = 1 + global row */
   for(i = 0; i < N; i++)
   {
      value = 1.0 + (double)me * N + i;
      b[i] = 3.0 * value;
      diag_j[nnz] = i;
      diag_a[nnz++] = 3.0;
      if(i > 0)
      {
         b[i] -= value - 1.0;
         diag_j[nnz] = i - 1;
         diag_a[nnz++] = -1.0;
      }
      if(i < N - 1)
      {
         b[i] += 0.5 * (value + 1.0);
         diag_j[nnz] = i + 1;
         diag_a[nnz++] = 0.5;
      }
      diag_i[i + 1] = nnz;
   }
   A.comm = MPI_COMM_WORLD;
   A.nrow_global = (long int)np * N;
   A.row_start = (long int)me * N;
   A.nrow_local = N;
   A.diag_i = diag_i;
   A.diag_j = diag_j;
   A.diag_a = diag_a;
   A.offd_i = offd_i;
   A.location = PARGEMSLR_C_HOST;

   err = PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
   if(!err) err = PargemslrSolverSetOption(solver, "ilu_droptol", "0");
   if(!err) err = PargemslrSolverSetup(solver, &A);
   if(!err) err = PargemslrSolverApply(solver, b, x, PARGEMSLR_C_HOST);
   for(i = 0; !err && i < N; i++)
   {
      value = 1.0 + (double)me * N + i;
      bad += !(fabs(x[i] - value) <= 1e-12 * value);
   }
   if(err || bad) printf("rank %d: error %d, %d wrong entries\n", me, err, bad);
   PargemslrSolverDestroy(&solver);
   bad += err != 0;
   MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   if(me == 0) printf("installed package check %s\n", bad ? "FAILED" : "passed");
   MPI_Finalize();
   return bad != 0;
}
