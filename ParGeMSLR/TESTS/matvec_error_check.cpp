/* a matrix-vector product that fails on one rank, with or without rows, stops FGMRES and the setup with an error on all ranks */
#include "pargemslr.hpp"
#include <cstdio>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *type, const char *what, int call)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s, %s, product %d\n", type, what, call);
   }
}

/* the product number _fail_at returns an error on the last rank and leaves y as it is */
template <typename T>
class FailingMatrix: public ParallelCsrMatrixClass<T>
{
public:
   int _fail_at = 0, _calls = 0;
   
   void FailAt(int call)
   {
      this->_fail_at = call;
      this->_calls = 0;
   }
   
   using ParallelCsrMatrixClass<T>::MatVec;
   virtual int MatVec( char trans, const T &alpha, const VectorClass<T> &x, const T &beta, VectorClass<T> &y)
   {
      this->_calls++;
      SequentialVectorClass<T> keep;
      bool fail = this->_calls == this->_fail_at && parallel_log::_grank == parallel_log::_gsize - 1;
      if(fail)
      {
         keep.Setup(y.GetLengthLocal());
         keep.Fill(T());
         keep.Axpy(T(1.0), y);
      }
      int err = ParallelCsrMatrixClass<T>::MatVec( trans, alpha, x, beta, y);
      if(fail)
      {
         y.Fill(T());
         y.Axpy(T(1.0), keep);
         err = PARGEMSLR_ERROR_FUNCTION_CALL_ERR;
      }
      return err;
   }
};

/* 5-point matrix without rows on the last rank, or only rows on the first one */
template <typename T>
static int SetupEmptyRanks(ParallelCsrMatrixClass<T> &A, bool only_first, parallel_log &parlog)
{
   const int np = parallel_log::_gsize, myid = parallel_log::_grank, s = 20, n = s * s, owners = only_first ? 1 : np - 1;
   std::vector<long int> starts(np + 1), I(1, 0), J;
   std::vector<T> V;
   for(int p = 0; p <= np; p++) starts[p] = p < owners ? (long int)n * p / owners : n;
   for(long int i = starts[myid]; i < starts[myid + 1]; i++)
   {
      const long int cols[5] = {i - s, i % s ? i - 1 : -1, i, i % s != s - 1 ? i + 1 : -1, i + s};
      for(int k = 0; k < 5; k++)
      {
         if(cols[k] < 0 || cols[k] >= n) continue;
         J.push_back(cols[k]);
         V.push_back(T(k == 2 ? 4.1 : -1.0));
      }
      I.push_back((long int)J.size());
   }
   return A.ReadFromDistributedCSR(starts.data(), 0, I.data(), J.data(), V.data(), parlog);
}

template <typename T>
static void CheckType(const char *type, int empty)
{
   typedef ParallelCsrMatrixClass<T>            Matrix;
   typedef ParallelVectorClass<T>               Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T>  Gemslr;

   parallel_log parlog;
   FailingMatrix<T> A;
   if(empty)
   {
      Check(SetupEmptyRanks(A, empty == 2, parlog) == PARGEMSLR_SUCCESS, type, "matrix with empty ranks", 0);
   }
   else
   {
      A.Laplacian(12, 12, 6, 1, 1, parallel_log::_gsize, 0.1, 0.1, 0.1, 0.0, parlog);
   }
   Vector x, b;
   x.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Fill(T(1.0));

   const int kdim = 4;
   for(int precondition = 0; precondition < 2; precondition++)
   {
      Gemslr precond;
      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
      params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
      params[PARGEMSLR_IO_PREPOSS_NCOMP_GLOBAL] = 4;
      params[PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL] = 1e-01;
      precond.SetWithParameterArray(params);
      precond.SetMatrix(A);
      
      FlexGmresClass<Matrix, Vector, T> solver;
      solver.SetMatrix(A);
      solver.SetPrintOption(-1);
      solver.SetKrylovSubspaceDimension(kdim);
      solver.SetMaxNumberIterations(200);
      solver.SetTolerance(1e-05);
      if(precondition)
      {
         solver.SetPreconditioner(precond);
      }
      const char *name = precondition ? "FGMRES with GeMSLR" : "FGMRES";
      A.FailAt(0);
      x.Fill(T());
      Check(solver.Setup(x, b) == PARGEMSLR_SUCCESS && solver.Solve(x, b) == PARGEMSLR_SUCCESS, type, name, 0);
      const int ncalls = A._calls, maxits = solver.GetNumberIterations();

      /* 1 is the first residual, 6 the residual at the restart */
      for(int call = 1; call <= ncalls + 1; call++)
      {
         A.FailAt(call);
         x.Fill(T());
         int err = solver.Solve(x, b);
         if(call <= ncalls)
         {
            /* no more products after it, a rank without rows is noticed at the end of the cycle */
            Check(err != PARGEMSLR_SUCCESS && A._calls <= call + (empty ? kdim + 1 : 0) && solver.GetNumberIterations() <= maxits, type, name, call);
            bool finite = true;
            for(int i = 0; i < x.GetLengthLocal(); i++) finite = finite && x[i] == x[i];
            Check(finite, type, "x after an error", call);
         }
         else
         {
            Check(err == PARGEMSLR_SUCCESS && solver.GetNumberIterations() == maxits, type, name, call);
         }
      }

      /* the first guess is the solution */
      Vector b1;
      b1.Setup(A.GetNumRowsLocal(), true, parlog);
      A.FailAt(0);
      x.Fill(T(1.0));
      A.MatVec('N', T(1.0), x, T(), b1);
      A.FailAt(1);
      Check(solver.Solve(x, b1) != PARGEMSLR_SUCCESS, type, "exact first guess", 1);
      A.FailAt(0);
      Check(solver.Solve(x, b1) == PARGEMSLR_SUCCESS && solver.GetNumberIterations() == 0, type, "exact first guess", 0);
   }

   for(int option = kGemslrLowrankNoRestart; option <= kGemslrLowrankSubspaceIteration; option++)
   {
      /* the low-rank correction of A calls the product in the setup */
      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
      params[PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL] = 1e-01;
      params[PARGEMSLR_IO_LR_ARNOLDI_OPTIONA] = option;
      params[PARGEMSLR_IO_LR_RANK_A] = 5;
      Gemslr precond;
      for(int call = 0; call <= 3; call++)
      {
         precond.Clear();
         precond.SetWithParameterArray(params);
         precond.SetMatrix(A);
         A.FailAt(call);
         int err = precond.Setup(x, b);
         Check(A._calls >= (call ? call : 3) && err == (call ? PARGEMSLR_ERROR_FUNCTION_CALL_ERR : PARGEMSLR_SUCCESS), type, "setup", call);
      }
      /* the setup can be repeated after an error */
      A.FailAt(0);
      Check(precond.Setup(x, b) == PARGEMSLR_SUCCESS && precond.Solve(x, b) == PARGEMSLR_SUCCESS, type, "setup after an error", 0);
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   for(int empty = 0; empty < (parallel_log::_gsize > 1 ? 3 : 1); empty++)
   {
      CheckType<float>("float", empty);
      CheckType<double>("double", empty);
      CheckType<complexs>("complexs", empty);
      CheckType<complexd>("complexd", empty);
   }
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "matvec error checks failed" : "matvec error checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
