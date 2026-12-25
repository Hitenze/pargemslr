/* a matrix-vector product that fails on one rank stops FGMRES and the setup with an error on all ranks */
#include "pargemslr.hpp"
#include <cstdio>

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

template <typename T>
static void CheckType(const char *type)
{
   typedef ParallelCsrMatrixClass<T>            Matrix;
   typedef ParallelVectorClass<T>               Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T>  Gemslr;

   parallel_log parlog;
   FailingMatrix<T> A;
   A.Laplacian(12, 12, 6, 1, 1, parallel_log::_gsize, 0.1, 0.1, 0.1, 0.0, parlog);
   Vector x, b;
   x.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Fill(T(1.0));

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
      solver.SetKrylovSubspaceDimension(4);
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
            /* no more products after it */
            Check(err != PARGEMSLR_SUCCESS && A._calls == call && solver.GetNumberIterations() <= maxits, type, name, call);
            bool finite = true;
            for(int i = 0; i < x.GetLengthLocal(); i++) finite = finite && x[i] == x[i];
            Check(finite, type, "x after an error", call);
         }
         else
         {
            Check(err == PARGEMSLR_SUCCESS && solver.GetNumberIterations() == maxits, type, name, call);
         }
      }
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
   CheckType<float>("float");
   CheckType<double>("double");
   CheckType<complexs>("complexs");
   CheckType<complexd>("complexd");
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "matvec error checks failed" : "matvec error checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
