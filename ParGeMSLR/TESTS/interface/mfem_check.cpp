/**
 * @file mfem_check.cpp
 * @brief Tests of the MFEM interface against the C++ classes.
 */

#include "pargemslr_mfem.hpp"
#include "native_solve.hpp"
#include "test_matrix.hpp"

#include <cstring>

using namespace mfem;

typedef real_t Scalar;

static const PargemslrScalarType kType = sizeof(Scalar) == sizeof(double) ? PARGEMSLR_C_DOUBLE : PARGEMSLR_C_FLOAT;
static int g_failed = 0;

static void Check(bool ok, const char *name)
{
   int local = ok ? 1 : 0, global;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!global)
   {
      g_failed ++;
      if(Mpi::Root()) { std::cout << "FAILED: " << name << std::endl; }
   }
}

static HypreParMatrix* CreateMatrix(const TestMatrix<Scalar> &A)
{
   std::vector<HYPRE_Int>    row_ptr(1, 0);
   std::vector<HYPRE_BigInt> cols;
   std::vector<Scalar>       vals;
   for(int i = 0 ; i < A.nloc ; i ++)
   {
      for(int k = A.di[i] ; k < A.di[i+1] ; k ++) { cols.push_back(A.start + A.dj[k]); vals.push_back(A.da[k]); }
      for(int k = A.oi[i] ; k < A.oi[i+1] ; k ++) { cols.push_back(A.map[A.oj[k]]); vals.push_back(A.oa[k]); }
      row_ptr.push_back((HYPRE_Int)cols.size());
   }
   HYPRE_BigInt starts[2] = {(HYPRE_BigInt)A.start, (HYPRE_BigInt)A.start + A.nloc};
   return new HypreParMatrix(A.comm, A.nloc, A.n, A.n, row_ptr.data(), cols.data(), vals.data(), starts, starts);
}

static bool Same(const Vector &v, const std::vector<Scalar> &values)
{
   return values.empty() || !memcmp(v.HostRead(), values.data(), values.size()*sizeof(Scalar));
}

static void TestSolve(const char *inputs, bool all_on_last)
{
   const double tol = sizeof(Scalar) == sizeof(double) ? 1e-8 : 1e-4;
   TestMatrix<Scalar>  A = Convection<Scalar>(MPI_COMM_WORLD, 20, 21, 22, 0.3, all_on_last);
   TestMatrix<Scalar>  C = Convection<Scalar>(MPI_COMM_WORLD, 11, 12, 13, -0.1, all_on_last);
   std::vector<Scalar> b_values = TestVector(A), x_native(A.nloc), z_native(A.nloc);
   PargemslrMatrix     view = A.View();
   int its_native = NativeSolve(kType, view, inputs, tol, 50, 200, b_values.data(), x_native.data(), z_native.data());
   Check(its_native > 0, "native solve");

   HypreParMatrix *mat = CreateMatrix(A), *mat2 = CreateMatrix(C);
   Vector b(A.nloc), x(A.nloc), r(A.nloc);
   for(int i = 0 ; i < A.nloc ; i ++) { b(i) = b_values[i]; }

   pargemslr::MfemPreconditioner precond;
   precond.SetOptionsFromFile(inputs);
   precond.SetOption("print_level", "0");

   /* MFEM solver */
   FGMRESSolver solver(MPI_COMM_WORLD);
   solver.SetRelTol(tol);
   solver.SetMaxIter(200);
   solver.SetKDim(50);
   solver.SetPrintLevel(-1);
   solver.SetPreconditioner(precond);
   solver.SetOperator(*mat);
   x = 0.0;
   solver.Mult(b, x);
   mat->Mult(x, r);
   r -= b;
   double res = std::sqrt(InnerProduct(MPI_COMM_WORLD, r, r) / InnerProduct(MPI_COMM_WORLD, b, b));
   if(Mpi::Root())
   {
      std::cout << "MFEM: " << solver.GetNumIterations() << " iterations, residual " << res
                << ", C++ classes: " << its_native << " iterations" << std::endl;
   }
   Check(solver.GetConverged() && res <= 2*tol, "converged");
   Check(solver.GetNumIterations() == its_native, "same iterations as the C++ classes");
   precond.Mult(b, x);
   Check(Same(x, z_native), "same preconditioner as the C++ classes");
   Check(precond.GetFill() > 0.0, "fill");

   /* hypre solver, builds the preconditioner itself */
   {
      pargemslr::MfemPreconditioner precond2(*mat);
      precond2.SetOptionsFromFile(inputs);
      precond2.SetOption("print_level", "0");
      HypreFGMRES hypre_solver(*mat);
      hypre_solver.SetTol(tol);
      hypre_solver.SetMaxIter(200);
      hypre_solver.SetKDim(50);
      hypre_solver.SetPreconditioner(precond2);
      hypre_solver.SetPrintLevel(0);
      x = 0.0;
      hypre_solver.Mult(b, x);
      mat->Mult(x, r);
      r -= b;
      res = std::sqrt(InnerProduct(MPI_COMM_WORLD, r, r) / InnerProduct(MPI_COMM_WORLD, b, b));
      HYPRE_Int its;
      HYPRE_ParCSRFlexGMRESGetNumIterations((HYPRE_Solver)hypre_solver, &its);
      Check(res <= 2*tol && its == its_native, "HypreFGMRES");
   }

   /* another matrix of another size, then the first one, then new options */
   Vector b2(C.nloc), x2(C.nloc);
   b2 = 1.0;
   precond.SetOperator(*mat2);
   precond.Mult(b2, x2);
   Check(IsFinite(x2.Norml2()), "another matrix");
   precond.SetOperator(*mat);
   precond.Mult(b, x);
   Check(Same(x, z_native), "SetOperator keeps the options");
   precond.SetOption("ilu_droptol", 1e-1);
   precond.Mult(b, r);
   Check(std::sqrt(InnerProduct(MPI_COMM_WORLD, r, r)) != std::sqrt(InnerProduct(MPI_COMM_WORLD, x, x)), "new options are used");

   delete mat;
   delete mat2;
}

static void TestErrors()
{
   pargemslr::MfemPreconditioner precond;
   precond.SetErrorMode(HypreSolver::IGNORE_HYPRE_ERRORS);
   precond.SetOption("no_such_option", "1");
   Check(strstr(HYPRE_GEMSLRGetErrorMessage(precond), "no_such_option") != NULL, "error message");
   Check(HYPRE_GetError() == 0, "the hypre error flag is cleared");

   /* an error of another hypre solver, any error here ends the program */
   TestMatrix<Scalar> A = Convection<Scalar>(MPI_COMM_WORLD, 6, 6, 6, 0.1, false);
   HypreParMatrix    *mat = CreateMatrix(A);
   Vector             b(A.nloc), x(A.nloc);
   HypreGMRES         gmres(*mat);
   gmres.SetTol(1e-14);
   gmres.SetMaxIter(1);
   b = 1.0;
   x = 0.0;
   gmres.Mult(b, x);
   Check(HYPRE_GetError() != 0, "the hypre error flag is set");
   pargemslr::MfemPreconditioner precond2(*mat);
   gmres.Mult(b, x);
   precond2.SetOption("ilu_droptol", 1e-2);
   precond2.Mult(b, x);
   gmres.Mult(b, x);
   Check(precond2.GetFill() > 0.0, "after the error of another solver");
   delete mat;
}

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   HYPRE_SetPrintErrorMode(0);
   MFEM_VERIFY(argc >= 2, "usage: mfem_check TESTS/parallel/inputs [other inputs]");
   for(int i = 1 ; i < argc ; i ++)
   {
      TestSolve(argv[i], false);
   }
   TestSolve(argv[1], true);
   TestErrors();
   if(Mpi::Root())
   {
      std::cout << (g_failed ? "MFEM interface checks failed" : "MFEM interface checks passed") << std::endl;
   }
   return g_failed != 0;
}
