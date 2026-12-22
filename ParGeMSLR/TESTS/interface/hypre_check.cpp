/**
 * @file hypre_check.cpp
 * @brief Tests of the hypre interface against the C++ classes.
 */

#include "HYPRE_pargemslr.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_krylov.h"
#include "native_solve.hpp"
#include "test_matrix.hpp"

#include <cstdio>
#include <cstring>
#include <string>

typedef HYPRE_Complex Scalar;

static const PargemslrScalarType kType = sizeof(Scalar) == sizeof(double) ? PARGEMSLR_C_DOUBLE : PARGEMSLR_C_FLOAT;
static int g_failed = 0;

static void Check(bool ok, const char *name)
{
   int local = ok ? 1 : 0, global, rank;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   if(!global)
   {
      g_failed ++;
      if(rank == 0) { fprintf(stderr, "FAILED: %s\n", name); }
   }
}

/* the hypre error flag, and clear it */
static int TakeError()
{
   int flag = (int)HYPRE_GetError();
   HYPRE_ClearAllErrors();
   return flag;
}

struct Problem
{
   TestMatrix<Scalar>  A;
   std::vector<Scalar> b;
   HYPRE_IJMatrix      ij_A;
   HYPRE_IJVector      ij_b, ij_x;
   HYPRE_ParCSRMatrix  par_A;
   HYPRE_ParVector     par_b, par_x;

   Problem(const TestMatrix<Scalar> &matrix) : A(matrix), b(TestVector(matrix))
   {
      HYPRE_BigInt first = A.start, last = A.start + A.nloc - 1;
      HYPRE_IJMatrixCreate(A.comm, first, last, first, last, &ij_A);
      HYPRE_IJMatrixSetObjectType(ij_A, HYPRE_PARCSR);
      HYPRE_IJMatrixInitialize(ij_A);
      std::vector<HYPRE_BigInt> cols;
      std::vector<Scalar>       vals;
      for(int i = 0 ; i < A.nloc ; i ++)
      {
         cols.clear();
         vals.clear();
         for(int k = A.di[i] ; k < A.di[i+1] ; k ++) { cols.push_back(A.start + A.dj[k]); vals.push_back(A.da[k]); }
         for(int k = A.oi[i] ; k < A.oi[i+1] ; k ++) { cols.push_back(A.map[A.oj[k]]); vals.push_back(A.oa[k]); }
         HYPRE_BigInt row = A.start + i;
         HYPRE_Int    ncols = (HYPRE_Int)cols.size();
         HYPRE_IJMatrixSetValues(ij_A, 1, &ncols, &row, cols.data(), vals.data());
      }
      HYPRE_IJMatrixAssemble(ij_A);
      HYPRE_IJMatrixGetObject(ij_A, (void**)&par_A);
      CreateVector(&ij_b, &par_b);
      CreateVector(&ij_x, &par_x);
      SetVector(ij_b, b);
      SetVector(ij_x, std::vector<Scalar>(A.nloc, 0.0));
   }

   ~Problem()
   {
      HYPRE_IJMatrixDestroy(ij_A);
      HYPRE_IJVectorDestroy(ij_b);
      HYPRE_IJVectorDestroy(ij_x);
   }

   void CreateVector(HYPRE_IJVector *ij_v, HYPRE_ParVector *par_v)
   {
      HYPRE_IJVectorCreate(A.comm, A.start, A.start + A.nloc - 1, ij_v);
      HYPRE_IJVectorSetObjectType(*ij_v, HYPRE_PARCSR);
      HYPRE_IJVectorInitialize(*ij_v);
      HYPRE_IJVectorAssemble(*ij_v);
      HYPRE_IJVectorGetObject(*ij_v, (void**)par_v);
   }

   void SetVector(HYPRE_IJVector ij_v, const std::vector<Scalar> &v)
   {
      HYPRE_IJVectorInitialize(ij_v);
      HYPRE_IJVectorSetValues(ij_v, A.nloc, NULL, v.data());
      HYPRE_IJVectorAssemble(ij_v);
   }

   std::vector<Scalar> GetX()
   {
      std::vector<Scalar> v(A.nloc);
      HYPRE_IJVectorGetValues(ij_x, A.nloc, NULL, v.data());
      return v;
   }
};

static bool Same(const std::vector<Scalar> &a, const std::vector<Scalar> &b)
{
   return a.size() == b.size() && (a.empty() || !memcmp(a.data(), b.data(), a.size()*sizeof(Scalar)));
}

static double RelativeResidual(Problem &p)
{
   HYPRE_ParVector r;
   HYPRE_IJVector  ij_r;
   HYPRE_Real      rr, bb;
   p.CreateVector(&ij_r, &r);
   HYPRE_ParVectorCopy(p.par_b, r);
   HYPRE_ParCSRMatrixMatvec(-1.0, p.par_A, p.par_x, 1.0, r);
   HYPRE_ParVectorInnerProd(r, r, &rr);
   HYPRE_ParVectorInnerProd(p.par_b, p.par_b, &bb);
   HYPRE_IJVectorDestroy(ij_r);
   return sqrt(rr / bb);
}

static void TestSolve(const char *inputs, bool all_on_last)
{
   int myid;
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   const double tol = sizeof(Scalar) == sizeof(double) ? 1e-8 : 1e-4;
   Problem p(Convection<Scalar>(MPI_COMM_WORLD, 20, 21, 22, 0.3, all_on_last));

   std::vector<Scalar> x_native(p.A.nloc), z_native(p.A.nloc);
   PargemslrMatrix view = p.A.View();
   int its_native = NativeSolve(kType, view, inputs, tol, 50, 200, p.b.data(), x_native.data(), z_native.data());
   Check(its_native > 0, "native solve");

   HYPRE_Solver precond, solver;
   HYPRE_GEMSLRCreateDefault(&precond);
   HYPRE_GEMSLRSetOptionsFromFile(precond, inputs);
   HYPRE_GEMSLRSetOption(precond, "print_level", "0");

   HYPRE_ParCSRFlexGMRESCreate(MPI_COMM_WORLD, &solver);
   HYPRE_ParCSRFlexGMRESSetKDim(solver, 50);
   HYPRE_ParCSRFlexGMRESSetMaxIter(solver, 200);
   HYPRE_ParCSRFlexGMRESSetTol(solver, tol);
   HYPRE_ParCSRFlexGMRESSetPrecond(solver, HYPRE_GEMSLRSolve, HYPRE_GEMSLRSetup, precond);
   HYPRE_ParCSRFlexGMRESSetup(solver, p.par_A, p.par_b, p.par_x);
   HYPRE_ParCSRFlexGMRESSolve(solver, p.par_A, p.par_b, p.par_x);
   HYPRE_Int its;
   HYPRE_ParCSRFlexGMRESGetNumIterations(solver, &its);
   Check(!TakeError(), "FlexGMRES");
   double res = RelativeResidual(p);
   if(myid == 0)
   {
      printf("hypre: %d iterations, residual %.2e, C++ classes: %d iterations\n", (int)its, res, its_native);
   }
   Check(its == its_native, "same iterations as the C++ classes");
   Check(res <= 2*tol, "residual");

   /* one application */
   HYPRE_GEMSLRSolve(precond, p.par_A, p.par_b, p.par_x);
   Check(!TakeError() && Same(p.GetX(), z_native), "same preconditioner as the C++ classes");

   HYPRE_Real nnz_ilu = 0, nnz_lowrank = -1;
   HYPRE_GEMSLRGetNumNonzeros(precond, &nnz_ilu, &nnz_lowrank);
   Check(!TakeError() && nnz_ilu > 0 && nnz_lowrank >= 0, "number of nonzeros");

   /* new values in the same solver, then the first matrix again */
   {
      Problem q(Convection<Scalar>(MPI_COMM_WORLD, 9, 10, 11, -0.2, all_on_last));
      HYPRE_GEMSLRSetup(precond, q.par_A, q.par_b, q.par_x);
      HYPRE_GEMSLRSolve(precond, q.par_A, q.par_b, q.par_x);
      Check(!TakeError(), "setup with another matrix");
   }
   HYPRE_GEMSLRSetup(precond, p.par_A, p.par_b, p.par_x);
   p.SetVector(p.ij_x, std::vector<Scalar>(p.A.nloc, 0.0));
   HYPRE_GEMSLRSolve(precond, p.par_A, p.par_b, p.par_x);
   Check(!TakeError() && Same(p.GetX(), z_native), "setup again");

   HYPRE_ParCSRFlexGMRESDestroy(solver);
   HYPRE_GEMSLRDestroy(precond);
   Check(!TakeError(), "destroy");
}

static void TestErrors()
{
   Problem p(Convection<Scalar>(MPI_COMM_WORLD, 6, 6, 6, 0.1, false));
   HYPRE_Solver precond = NULL;

   HYPRE_GEMSLRCreateDefault(NULL);
   Check(TakeError(), "create without output");
   HYPRE_GEMSLRSetup(NULL, p.par_A, p.par_b, p.par_x);
   Check(TakeError(), "setup without solver");
   HYPRE_GEMSLRDestroy(NULL);
   Check(!TakeError(), "destroy of NULL");

   HYPRE_GEMSLRCreateDefault(&precond);
   Check(!TakeError(), "create");
   HYPRE_GEMSLRSetOption(precond, "no_such_option", "1");
   Check(TakeError(), "unknown option");
   HYPRE_GEMSLRSetOption(precond, "ilu_droptol", "abc");
   Check(TakeError(), "invalid value");
   HYPRE_GEMSLRSolve(precond, p.par_A, p.par_b, p.par_x);
   Check(TakeError(), "solve before setup");
   HYPRE_GEMSLRSetup(precond, NULL, p.par_b, p.par_x);
   Check(TakeError(), "setup without matrix");

   HYPRE_GEMSLRSetup(precond, p.par_A, NULL, NULL);
   HYPRE_GEMSLRSolve(precond, p.par_A, p.par_b, p.par_x);
   Check(!TakeError(), "works after errors, and the setup needs no vectors");
   HYPRE_GEMSLRDestroy(precond);

   /* a missing file is an error, but the solver has the default options, as before */
   HYPRE_GEMSLRCreateFromFile(&precond, "no_such_file");
   Check(TakeError() && precond, "missing file");
   HYPRE_GEMSLRSetOption(precond, "print_level", "0");
   HYPRE_GEMSLRSetup(precond, p.par_A, p.par_b, p.par_x);
   Check(!TakeError(), "default options after a missing file");
   HYPRE_GEMSLRDestroy(precond);

   /* rectangular matrix */
   HYPRE_IJMatrix     ij_R;
   HYPRE_ParCSRMatrix R;
   HYPRE_BigInt       first = p.A.start, last = p.A.start + p.A.nloc - 1;
   HYPRE_IJMatrixCreate(MPI_COMM_WORLD, first, last, 2*first, 2*last + 1, &ij_R);
   HYPRE_IJMatrixSetObjectType(ij_R, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(ij_R);
   for(HYPRE_BigInt i = first ; i <= last ; i ++)
   {
      HYPRE_Int    one = 1;
      HYPRE_BigInt col = 2*i;
      Scalar       value = 1.0;
      HYPRE_IJMatrixSetValues(ij_R, 1, &one, &i, &col, &value);
   }
   HYPRE_IJMatrixAssemble(ij_R);
   HYPRE_IJMatrixGetObject(ij_R, (void**)&R);
   HYPRE_GEMSLRCreateDefault(&precond);
   HYPRE_GEMSLRSetup(precond, R, p.par_b, p.par_x);
   Check(TakeError(), "rectangular matrix");
   HYPRE_GEMSLRDestroy(precond);
   HYPRE_IJMatrixDestroy(ij_R);
}

/* the calls of older programs */
static void TestOldCalls()
{
   Problem p(Convection<Scalar>(MPI_COMM_WORLD, 8, 8, 8, 0.1, false));
   HYPRE_Solver precond, solver;
   HYPRE_InitGemslr();
   HYPRE_GEMSLRCreate(&precond);
   HYPRE_ParCSRFlexGMRESCreate(MPI_COMM_WORLD, &solver);
   HYPRE_ParCSRFlexGMRESSetMaxIter(solver, 100);
   HYPRE_ParCSRFlexGMRESSetTol(solver, 1e-4);
   HYPRE_FlexGMRESSetPrecond(solver, (HYPRE_PtrToSolverFcn)HYPRE_GEMSLRSolve, (HYPRE_PtrToSolverFcn)HYPRE_GEMSLRSetup, precond);
   HYPRE_ParCSRFlexGMRESSetup(solver, p.par_A, p.par_b, p.par_x);
   HYPRE_ParCSRFlexGMRESSolve(solver, p.par_A, p.par_b, p.par_x);
   Check(!TakeError() && RelativeResidual(p) < 2e-4, "older calls");
   HYPRE_ParCSRFlexGMRESDestroy(solver);
   HYPRE_GEMSLRDestroy(precond);
   HYPRE_FinalizeGemslr();
   Check(!TakeError(), "finalize");
}

int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   HYPRE_Initialize();
   HYPRE_SetPrintErrorMode(0);
   int myid;
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   if(argc < 2)
   {
      if(myid == 0) { fprintf(stderr, "usage: %s TESTS/parallel/inputs [other inputs]\n", argv[0]); }
      MPI_Abort(MPI_COMM_WORLD, 1);
   }
   for(int i = 1 ; i < argc ; i ++)
   {
      TestSolve(argv[i], false);
   }
   TestSolve(argv[1], true);
   TestErrors();
   TestOldCalls();
   if(myid == 0)
   {
      printf("%s\n", g_failed ? "hypre interface checks failed" : "hypre interface checks passed");
   }
   HYPRE_Finalize();
   MPI_Finalize();
   return g_failed != 0;
}
