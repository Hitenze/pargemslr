/**
 * @file example_hypre.c
 * @brief Laplacian on the unit cube with hypre and GeMSLR.
 * @details mpiexec -n 4 ./example_hypre [n] [file in the format of TESTS/parallel/inputs]
 */

#include <stdio.h>
#include <stdlib.h>
#include "HYPRE_IJ_mv.h"
#include "HYPRE_pargemslr.h"

int main(int argc, char **argv)
{
   int                np, myid;
   HYPRE_BigInt       n, first, last, row;
   HYPRE_IJMatrix     ij_A;
   HYPRE_IJVector     ij_b, ij_x;
   HYPRE_ParCSRMatrix A;
   HYPRE_ParVector    b, x;
   HYPRE_Solver       precond, solver;
   HYPRE_Int          its, error;
   HYPRE_Real         residual;

   MPI_Init(&argc, &argv);
   HYPRE_Initialize();
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   n = argc > 1 ? atoi(argv[1]) : 30;
   first = n*n*n * myid / np;
   last = n*n*n * (myid + 1) / np - 1;

   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, first, last, first, last, &ij_A);
   HYPRE_IJMatrixSetObjectType(ij_A, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(ij_A);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, first, last, &ij_b);
   HYPRE_IJVectorSetObjectType(ij_b, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(ij_b);
   HYPRE_IJVectorCreate(MPI_COMM_WORLD, first, last, &ij_x);
   HYPRE_IJVectorSetObjectType(ij_x, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(ij_x);
   for(row = first ; row <= last ; row ++)
   {
      HYPRE_BigInt  i = row % n, j = row / n % n, k = row / n / n, cols[7];
      HYPRE_Complex vals[7], one = 1.0, zero = 0.0;
      HYPRE_Int     ncols = 0;
      if(k > 0)   { cols[ncols] = row - n*n; vals[ncols++] = -1.0; }
      if(j > 0)   { cols[ncols] = row - n;   vals[ncols++] = -1.0; }
      if(i > 0)   { cols[ncols] = row - 1;   vals[ncols++] = -1.0; }
      cols[ncols] = row;
      vals[ncols++] = 6.0;
      if(i < n-1) { cols[ncols] = row + 1;   vals[ncols++] = -1.0; }
      if(j < n-1) { cols[ncols] = row + n;   vals[ncols++] = -1.0; }
      if(k < n-1) { cols[ncols] = row + n*n; vals[ncols++] = -1.0; }
      HYPRE_IJMatrixSetValues(ij_A, 1, &ncols, &row, cols, vals);
      HYPRE_IJVectorSetValues(ij_b, 1, &row, &one);
      HYPRE_IJVectorSetValues(ij_x, 1, &row, &zero);
   }
   HYPRE_IJMatrixAssemble(ij_A);
   HYPRE_IJVectorAssemble(ij_b);
   HYPRE_IJVectorAssemble(ij_x);
   HYPRE_IJMatrixGetObject(ij_A, (void**)&A);
   HYPRE_IJVectorGetObject(ij_b, (void**)&b);
   HYPRE_IJVectorGetObject(ij_x, (void**)&x);

   HYPRE_GEMSLRCreateDefault(&precond);
   if(argc > 2)
   {
      HYPRE_GEMSLRSetOptionsFromFile(precond, argv[2]);
      HYPRE_GEMSLRSetOption(precond, "print_level", "0");
   }
   else
   {
      HYPRE_GEMSLRSetOption(precond, "ilu_droptol", "1e-3");
   }

   HYPRE_ParCSRFlexGMRESCreate(MPI_COMM_WORLD, &solver);
   HYPRE_ParCSRFlexGMRESSetKDim(solver, 50);
   HYPRE_ParCSRFlexGMRESSetMaxIter(solver, 500);
   HYPRE_ParCSRFlexGMRESSetTol(solver, 1e-8);
   HYPRE_ParCSRFlexGMRESSetPrecond(solver, HYPRE_GEMSLRSolve, HYPRE_GEMSLRSetup, precond);
   HYPRE_ParCSRFlexGMRESSetup(solver, A, b, x);
   HYPRE_ParCSRFlexGMRESSolve(solver, A, b, x);
   HYPRE_ParCSRFlexGMRESGetNumIterations(solver, &its);
   HYPRE_ParCSRFlexGMRESGetFinalRelativeResidualNorm(solver, &residual);
   error = HYPRE_GetError();
   if(myid == 0)
   {
      if(error) { printf("hypre error %d: %s\n", (int)error, HYPRE_GEMSLRGetErrorMessage(precond)); }
      printf("Iterations %d, relative residual %.3e\n", (int)its, (double)residual);
   }

   HYPRE_ParCSRFlexGMRESDestroy(solver);
   HYPRE_GEMSLRDestroy(precond);
   HYPRE_IJMatrixDestroy(ij_A);
   HYPRE_IJVectorDestroy(ij_b);
   HYPRE_IJVectorDestroy(ij_x);
   HYPRE_Finalize();
   MPI_Finalize();
   return error != 0;
}
