/* copies and moved objects must give the same result, before and after the setup, also when the original is gone */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

static void Check(bool ok, const char *name, int a, int b, int c, int d)
{
   int local = ok, global;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(global) return;
   nfail++;
   if(parallel_log::_grank == 0) printf("FAIL %s, case %d %d %d, way %d\n", name, a, b, c, d);
}

template <typename T>
static bool Same(const std::vector<T> &a, const std::vector<T> &b)
{
   bool ok = a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
   for(const T &v : a) ok = ok && std::isfinite((double)PargemslrAbs(v));
   return ok;
}

/* way 0 and 1: copy, 2 and 3: move. The object of the = operator was used before. */
template <typename ObjectType>
static std::unique_ptr<ObjectType> Transfer(ObjectType &from, std::unique_ptr<ObjectType> used, int way)
{
   switch(way)
   {
      case 0: return std::unique_ptr<ObjectType>(new ObjectType(from));
      case 1: *used = from; return used;
      case 2: return std::unique_ptr<ObjectType>(new ObjectType(std::move(from)));
      default: *used = std::move(from); return used;
   }
}

/* options that are not the default */
template <typename PrecondType>
static void SetOptions(PrecondType &precond, int b_precond, bool inner)
{
   precond.SetPreconditionerOptionB(b_precond);
   precond.SetNumLevels(3);
   precond.SetNumSubdomains(4);
   precond.SetIluDropTolB(1e-01);
   precond.SetIluDropTolC(5e-02);
   precond.SetIluMaxRowNnzB(4);
   precond.SetIluMaxRowNnzC(5);
   precond.SetLowRankRanksTopLevel(6);
   precond.SetLowRankRanksOtherLevels(3);
   precond.SetLowRankArnoldiFactorTopLevel(2.5);
   precond.SetLowRankThresholdTopLevel(1e-03);
   precond.SetBIluDropTolB(2e-01);
   precond.SetBLowRankRanksTopLevel(2);
   precond.SetInnerIterationOption(inner);
   precond.SetPrintOption(-1);
}

/* one preconditioning step, then FGMRES with this preconditioner */
template <class MatrixType, class VectorType, typename T, typename PrecondType>
static std::vector<T> Apply(MatrixType &A, VectorType &x, VectorType &b, PrecondType &precond)
{
   const int n = x.GetLengthLocal();
   pargemslr_global::_mersenne_twister_engine.seed(0);
   x.Fill(T(0.0));
   std::vector<T> result;
   if(precond.Setup(x, b) != PARGEMSLR_SUCCESS || precond.Solve(x, b) != PARGEMSLR_SUCCESS)
   {
      result.push_back(T(NAN));
      return result;
   }
   result.assign(x.GetData(), x.GetData() + n);

   FlexGmresClass<MatrixType, VectorType, T> solver;
   x.Fill(T(0.0));
   solver.SetMatrix(A);
   solver.SetPreconditioner(precond);
   solver.SetMaxNumberIterations(8);
   solver.SetPrintOption(-1);
   solver.Setup(x, b);
   solver.Solve(x, b);
   result.insert(result.end(), x.GetData(), x.GetData() + n);
   result.push_back(T(solver.GetNumberIterations()));
   result.push_back(T(precond.GetNumNonzeros()));
   return result;
}

template <class MatrixType, class VectorType, typename T, typename PrecondType, typename OptionType>
static void CheckPreconditioner(const char *name, MatrixType &A, VectorType &x, VectorType &b, OptionType options, int c1, int c2, int c3)
{
   auto create = [&]()
   {
      std::unique_ptr<PrecondType> precond(new PrecondType());
      precond->SetMatrix(A);
      options(*precond);
      return precond;
   };
   std::unique_ptr<PrecondType> precond = create();
   const std::vector<T> expected = Apply<MatrixType, VectorType, T>(A, x, b, *precond);
   Check(Same(expected, expected), name, c1, c2, c3, -1);

   for(int way = 0; way < 4; way++)
   {
      /* before the setup */
      std::unique_ptr<PrecondType> from = create(), used = create(), to;
      used->Setup(x, b);
      to = Transfer(*from, std::move(used), way);
      from.reset();
      Check(Same(expected, Apply<MatrixType, VectorType, T>(A, x, b, *to)), name, c1, c2, c3, way);

      /* after the setup, the original of a copy still works, a moved object can be used again */
      from = create();
      used = create();
      pargemslr_global::_mersenne_twister_engine.seed(0);
      from->Setup(x, b);
      used->Setup(x, b);
      to = Transfer(*from, std::move(used), way);
      Check(Same(expected, Apply<MatrixType, VectorType, T>(A, x, b, *to)), name, c1, c2, c3, 10 + way);
      if(way >= 2)
      {
         from->SetMatrix(A);
         options(*from);
      }
      Check(Same(expected, Apply<MatrixType, VectorType, T>(A, x, b, *from)), name, c1, c2, c3, 20 + way);
      from.reset();
      Check(Same(expected, Apply<MatrixType, VectorType, T>(A, x, b, *to)), name, c1, c2, c3, 30 + way);
   }
}

template <typename T>
static void CheckAll(parallel_log &parlog, int np)
{
   typedef ParallelCsrMatrixClass<T>             Matrix;
   typedef ParallelVectorClass<T>                Vector;
   typedef CsrMatrixClass<T>                     LocalMatrix;
   typedef SequentialVectorClass<T>              LocalVector;
   typedef ParallelGemslrClass<Matrix, Vector, T>    Precond;
   typedef GemslrClass<LocalMatrix, LocalVector, T>  LocalPrecond;
   typedef IluClass<LocalMatrix, LocalVector, T>     LocalIlu;
   typedef BlockJacobiClass<Matrix, Vector, LocalMatrix, LocalVector, T> BlockJacobi;

   {
      std::unique_ptr<Matrix> A(new Matrix());
      A->Laplacian(7, 6, 5, 1, 1, np, 0.1, 0.2, 0.3, 0.05, parlog);
      A->SetupMatvec();
      const int n = A->GetNumRowsLocal();
      Vector x, y, b;
      x.Setup(n, true, parlog);
      y.Setup(n, true, parlog);
      b.Setup(n, true, parlog);
      for(int i = 0; i < n; i++) b[i] = T(1.0 + (i % 7));

      for(int precond : {(int)kGemslrGlobalPrecondBJ, (int)kGemslrGlobalPrecondESMSLR, (int)kGemslrGlobalPrecondGeMSLR})
      {
         for(int b_precond : {(int)kGemslrBSolveILUT, (int)kGemslrBSolveILUK, (int)kGemslrBSolveGemslr})
         {
            for(int extra = 0; extra < 4; extra++)
            {
               /* the inner iterations, column matching and the block low-rank setup do not depend on the B solver */
               if(b_precond != kGemslrBSolveILUT && extra > 0) continue;
               auto options = [&](Precond &p)
               {
                  SetOptions(p, b_precond, extra % 2 == 0);
                  p.SetGlobalPrecondOption(precond);
                  p.SetMatchingOption(extra == 2 ? 2 : 0);
                  p.SetLowRankBlockSize(extra == 3 ? 4 : 1);
               };
               CheckPreconditioner<Matrix, Vector, T, Precond>("parallel GeMSLR", *A, x, b, options, precond, b_precond, extra);
            }
         }
      }

      for(int local = 0; local < 2; local++)
      {
         auto options = [&](BlockJacobi &p)
         {
            if(local)
            {
               LocalPrecond *gemslr = new LocalPrecond();
               SetOptions(*gemslr, (int)kGemslrBSolveILUT, true);
               p.SetLocalPreconditionerP(gemslr);
            }
            else
            {
               LocalIlu *ilu = new LocalIlu();
               ilu->SetDropTolerance(1e-01);
               ilu->SetMaxNnzPerRow(3);
               p.SetLocalPreconditionerP(ilu);
            }
            p.SetOwnLocalPreconditioner(true);
         };
         CheckPreconditioner<Matrix, Vector, T, BlockJacobi>("block Jacobi", *A, x, b, options, local, 0, 0);
      }

      /* the matrix itself, with its communication pattern */
      A->MatVec('N', T(1.0), b, T(0.0), y);
      const std::vector<T> expected(y.GetData(), y.GetData() + n);
      for(int way = 0; way < 4; way++)
      {
         std::unique_ptr<Matrix> from(new Matrix(*A)), used(new Matrix(*A)), to;
         to = Transfer(*from, std::move(used), way);
         from.reset();
         to->MatVec('N', T(1.0), b, T(0.0), y);
         Check(Same(expected, std::vector<T>(y.GetData(), y.GetData() + n)), "matrix", 0, 0, 0, way);
      }
   }

   LocalMatrix A;
   A.Laplacian(7, 7, 7, 0.1, 0.2, 0.3, 0.05);
   const int n = A.GetNumRowsLocal();
   LocalVector x, b;
   x.Setup(n, true);
   b.Setup(n, true);
   for(int i = 0; i < n; i++) b[i] = T(1.0 + (i % 7));
   for(int b_precond : {(int)kGemslrBSolveILUT, (int)kGemslrBSolveILUK, (int)kGemslrBSolveGemslr})
   {
      for(int inner = 0; inner < 2; inner++)
      {
         auto options = [&](LocalPrecond &p) { SetOptions(p, b_precond, inner == 1); };
         CheckPreconditioner<LocalMatrix, LocalVector, T, LocalPrecond>("sequential GeMSLR", A, x, b, options, b_precond, inner, 0);
      }
   }
   for(int option : {(int)kIluOptionILUT, (int)kIluOptionILUK})
   {
      for(int perm : {(int)kIluReorderingNo, (int)kIluReorderingAmd, (int)kIluReorderingDdpq})
      {
         if(perm == kIluReorderingDdpq && option == kIluOptionILUK) continue; /* not supported */
         auto options = [&](LocalIlu &p)
         {
            p.SetOption(option);
            p.SetPermutationOption(perm);
            p.SetDropTolerance(1e-01);
            p.SetMaxNnzPerRow(3);
            p.SetLevelOfFill(2);
            p.SetPrintOption(-1);
         };
         CheckPreconditioner<LocalMatrix, LocalVector, T, LocalIlu>("ILU", A, x, b, options, option, perm, 0);
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      int np;
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      CheckAll<double>(parlog, np);
      CheckAll<complexd>(parlog, np);
      CheckAll<float>(parlog, np);
      CheckAll<complexs>(parlog, np);
      if(parallel_log::_grank == 0) printf(nfail ? "copy and move check failed\n" : "copy and move check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
