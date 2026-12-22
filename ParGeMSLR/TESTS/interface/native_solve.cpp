/**
 * @file native_solve.cpp
 * @brief Reference solution with the C++ classes, for the tests of the interfaces.
 */

#include "native_solve.hpp"
#include "../parallel/io_par.hpp"

template <typename T>
static int Solve(const PargemslrMatrix &A, const char *inputs, double tol, int kdim, int maxits,
                 const T *b_in, T *x_out, T *precond_b)
{
   typedef ParallelCsrMatrixClass<T> MatrixType;
   typedef ParallelVectorClass<T>    VectorType;

   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   if(read_inputs_from_file(inputs, params) != PARGEMSLR_SUCCESS)
   {
      return -1;
   }
   params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = 0;

   const bool init = parallel_log::_gcomm == NULL;
   if(init)
   {
      PargemslrInitMpi(MPI_COMM_WORLD);
   }
   int its;
   {
      const int n = A.nrow_local, diag_nnz = A.diag_i[n], offd_nnz = A.offd_i[n];
      parallel_log parlog(A.comm);
      MatrixType mat;
      mat.Setup(n, A.row_start, A.nrow_global, n, A.row_start, A.nrow_global, parlog);
      mat.GetDiagMat().Setup(n, n, diag_nnz);
      mat.GetOffdMat().Setup(n, A.ncol_offd, offd_nnz);
      mat.GetOffdMap().Setup(A.ncol_offd);
      std::copy(A.diag_i, A.diag_i + n + 1, mat.GetDiagMat().GetI());
      std::copy(A.diag_j, A.diag_j + diag_nnz, mat.GetDiagMat().GetJ());
      std::copy((const T*)A.diag_a, (const T*)A.diag_a + diag_nnz, mat.GetDiagMat().GetData());
      std::copy(A.offd_i, A.offd_i + n + 1, mat.GetOffdMat().GetI());
      std::copy(A.offd_j, A.offd_j + offd_nnz, mat.GetOffdMat().GetJ());
      std::copy((const T*)A.offd_a, (const T*)A.offd_a + offd_nnz, mat.GetOffdMat().GetData());
      std::copy(A.offd_map, A.offd_map + A.ncol_offd, mat.GetOffdMap().GetData());
      mat.SetupMatvec();

      VectorType x, b, z;
      x.Setup(n, true, parlog);
      b.Setup(n, true, parlog);
      z.Setup(n, true, parlog);
      std::copy(b_in, b_in + n, b.GetData());

      ParallelGemslrClass<MatrixType, VectorType, T> precond;
      FlexGmresClass<MatrixType, VectorType, T>      solver;
      pargemslr_global::_mersenne_twister_engine.seed(0);
      solver.SetMatrix(mat);
      solver.SetWithParameterArray(params);
      solver.SetTolerance(tol);
      solver.SetKrylovSubspaceDimension(kdim);
      solver.SetMaxNumberIterations(maxits);
      solver.SetPrintOption(-1);
      solver.SetSolveLocation(kMemoryHost);
      precond.SetMatrix(mat);
      precond.SetWithParameterArray(params);
      precond.SetSolveLocation(kMemoryHost);
      solver.SetPreconditioner(precond);
      solver.Setup(x, b);
      precond.Solve(z, b);
      solver.Solve(x, b);
      its = solver.GetNumberIterations();
      std::copy(x.GetData(), x.GetData() + n, x_out);
      std::copy(z.GetData(), z.GetData() + n, precond_b);
      precond.Clear();
   }
   if(init)
   {
      PargemslrFinalizeMpi();
   }
   return its;
}

int NativeSolve(PargemslrScalarType type, const PargemslrMatrix &A, const char *inputs, double tol, int kdim, int maxits,
                const void *b, void *x, void *precond_b)
{
   switch(type)
   {
      case PARGEMSLR_C_FLOAT:
         return Solve<float>(A, inputs, tol, kdim, maxits, (const float*)b, (float*)x, (float*)precond_b);
      case PARGEMSLR_C_DOUBLE:
         return Solve<double>(A, inputs, tol, kdim, maxits, (const double*)b, (double*)x, (double*)precond_b);
      case PARGEMSLR_C_COMPLEX_FLOAT:
         return Solve<complexs>(A, inputs, tol, kdim, maxits, (const complexs*)b, (complexs*)x, (complexs*)precond_b);
      default:
         return Solve<complexd>(A, inputs, tol, kdim, maxits, (const complexd*)b, (complexd*)x, (complexd*)precond_b);
   }
}
