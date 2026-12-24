/* dense matrices whose number of entries does not fit in an int: an error on all ranks, no crash and no hang */
#include "pargemslr.hpp"
#include <cstdio>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *type, const char *what)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s, %s\n", type, what);
   }
}

template <typename T>
static void CheckMatrix(const char *type)
{
   /* the int products are negative, too small, zero, and negative by one row */
   const int sizes[][2] = {{45000000, 51}, {90000000, 51}, {65536, 65536}, {46341, 46341}};
   DenseMatrixClass<T> A, B, C;
   T value = T(1.0);
   for(const auto &size : sizes)
   {
      const int m = size[0], n = size[1];
      A.Setup(3, 2, kMemoryHost, true);
      Check(A.Setup(m, n, kMemoryHost, true) != PARGEMSLR_SUCCESS && A.GetData() == NULL && A.GetNumRowsLocal() == 0 && A.GetNumColsLocal() == 0, type, "setup of a large matrix");
      Check(B.SetupPtr(&value, 1, n, m, kMemoryHost) != PARGEMSLR_SUCCESS && B.GetData() == NULL && B.GetNumRowsLocal() == 0, type, "large matrix from a pointer");
      Check(A.Setup(3, 2, kMemoryHost, true) == PARGEMSLR_SUCCESS && A.GetData() != NULL && A(2, 1) == T(0.0), type, "small matrix after a large one");
   }
   A.Setup(65536, 1, kMemoryHost, true);
   B.Setup(1, 65536, kMemoryHost, true);
   Check(DenseMatrixMatMat(T(1.0), A, 'N', B, 'N', T(0.0), C) != PARGEMSLR_SUCCESS, type, "large product");
   Check(DenseMatrixMatMat(T(1.0), B, 'N', A, 'N', T(0.0), C) == PARGEMSLR_SUCCESS && C(0, 0) == T(0.0), type, "small product");
}

/* a diagonal matrix, all but a few rows on the last rank */
template <typename T>
static void SetupMatrix(ParallelCsrMatrixClass<T> &A, int n, int nsmall, parallel_log &parlog)
{
   const int np = parallel_log::_gsize, myid = parallel_log::_grank;
   std::vector<long int> starts(np + 1), I(1, 0), J;
   std::vector<T> V;
   for(int p = 0; p <= np; p++) starts[p] = p < np ? (long int)p * nsmall : (long int)(np - 1) * nsmall + n;
   for(long int i = starts[myid]; i < starts[myid + 1]; i++)
   {
      J.push_back(i);
      V.push_back(T(1.0 + i % 5));
      I.push_back((long int)J.size());
   }
   Check(A.ReadFromDistributedCSR(starts.data(), 0, I.data(), J.data(), V.data(), parlog) == PARGEMSLR_SUCCESS, "matrix", "setup");
}

template <typename T>
static void CheckSolvers(const char *type)
{
   typedef ParallelCsrMatrixClass<T>            Matrix;
   typedef ParallelVectorClass<T>               Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T> Precond;

   /* only the last rank has too many entries */
   const int n = 220000, ncols = 10000;
   parallel_log parlog;
   Matrix A;
   SetupMatrix(A, n, 700, parlog);
   Vector x, b;
   x.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Fill(T(1.0));

   {
      FlexGmresClass<Matrix, Vector, T> solver;
      solver.SetMatrix(A);
      solver.SetPrintOption(-1);
      solver.SetKrylovSubspaceDimension(ncols);
      solver.SetMaxNumberIterations(20);
      Check(solver.Setup(x, b) == PARGEMSLR_SUCCESS && solver.Solve(x, b) != PARGEMSLR_SUCCESS, type, "FGMRES with a large basis");
      solver.SetKrylovSubspaceDimension(10);
      Check(solver.Solve(x, b) == PARGEMSLR_SUCCESS && solver.GetFinalRelativeResidual() < 1e-3, type, "FGMRES with a small basis");
   }

   for(int option : {(int)kGemslrLowrankNoRestart, (int)kGemslrLowrankThickRestart, (int)kGemslrLowrankSubspaceIteration})
   for(int block_size : {0, 8})
   {
      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondBJ;
      params[PARGEMSLR_IO_LR_ARNOLDI_OPTIONA] = option;
      params[PARGEMSLR_IO_LR_RANK_FACTORA] = params[PARGEMSLR_IO_LR_ARNOLDI_FACTORA] = params[PARGEMSLR_IO_LR_MAXITSA] = 1;
      params[PARGEMSLR_IO_LR_BLOCK_SIZE] = block_size;
      Precond precond;
      params[PARGEMSLR_IO_LR_RANK_A] = ncols;
      precond.SetWithParameterArray(params);
      precond.SetMatrix(A);
      Check(precond.Setup(x, b) != PARGEMSLR_SUCCESS && precond.Solve(x, b) != PARGEMSLR_SUCCESS, type, "low-rank correction with a large basis");
      params[PARGEMSLR_IO_LR_RANK_A] = 2;
      precond.SetWithParameterArray(params);
      Check(precond.Setup(x, b) == PARGEMSLR_SUCCESS && precond.Solve(x, b) == PARGEMSLR_SUCCESS, type, "low-rank correction with a small basis");
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckMatrix<float>("float");
   CheckMatrix<double>("double");
   CheckMatrix<complexs>("complexs");
   CheckMatrix<complexd>("complexd");
   CheckSolvers<float>("float");
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "dense size checks failed" : "dense size checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
