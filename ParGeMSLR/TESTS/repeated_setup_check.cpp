/* a preconditioner that was set up before with other options must give the same result as a new one */
#include "pargemslr.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

template <typename T>
static void CheckAll(const char *type, parallel_log &parlog)
{
   typedef ParallelCsrMatrixClass<T>                  Matrix;
   typedef ParallelVectorClass<T>                     Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T>     Precond;

   int np;
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   Matrix A;
   A.Laplacian(8, 8, 8, 1, 1, np, 0.1, 0.2, 0.3, 0.05, parlog);
   const int n = A.GetNumRowsLocal();
   Vector x, b;
   x.Setup(n, true, parlog);
   b.Setup(n, true, parlog);
   for(int i = 0; i < n; i++) b[i] = T(1.0 + i % 7);

   /* one setup and solve, Clear keeps the options of the ILU and of the last level */
   auto apply = [&](Precond &precond, int global_precond, int partition)
   {
      precond.Clear();
      precond.SetPrintOption(-1);
      precond.SetNumLevels(5);
      precond.SetMatrix(A);
      precond.SetGlobalPrecondOption(global_precond);
      precond.SetPartitionOption(partition);
      pargemslr_global::_mersenne_twister_engine.seed(0);
      x.Fill(T(0.0));
      const bool ok = precond.Setup(x, b) == PARGEMSLR_SUCCESS && precond.Solve(x, b) == PARGEMSLR_SUCCESS;
      std::vector<T> result(x.GetData(), x.GetData() + n);
      result.push_back(T(ok ? 1.0 : 0.0));
      result.push_back(T(precond.GetNumNonzeros()));
      return result;
   };

   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   params[PARGEMSLR_IO_ILU_DROPTOL_C_GLOBAL] = 1e-01;
   const int options[5][2] = {{kGemslrGlobalPrecondBJ, kGemslrPartitionRKway},
                              {kGemslrGlobalPrecondESMSLR, kGemslrPartitionRKway}, {kGemslrGlobalPrecondESMSLR, kGemslrPartitionND},
                              {kGemslrGlobalPrecondGeMSLR, kGemslrPartitionRKway}, {kGemslrGlobalPrecondGeMSLR, kGemslrPartitionND}};
   for(int c_solve : {(int)kGemslrCSolveILUT, (int)kGemslrCSolveILUK, (int)kGemslrCSolveBJILUT, (int)kGemslrCSolveBJILUK})
   {
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = c_solve;
      for(const int *second : options)
      {
         Precond fresh;
         fresh.SetWithParameterArray(params);
         const std::vector<T> expected = apply(fresh, second[0], second[1]);
         for(const int *first : options)
         {
            Precond used;
            used.SetWithParameterArray(params);
            apply(used, first[0], first[1]);
            const std::vector<T> result = apply(used, second[0], second[1]);
            int ok = expected[n] == T(1.0) && !std::memcmp(expected.data(), result.data(), expected.size() * sizeof(T)), all_ok;
            MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if(!all_ok)
            {
               nfail++;
               if(parallel_log::_grank == 0) printf("FAIL %s, C solve %d, setup %d %d after %d %d\n", type, c_solve, second[0], second[1], first[0], first[1]);
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      CheckAll<double>("double", parlog);
      CheckAll<complexs>("complex float", parlog);
      if(parallel_log::_grank == 0) printf(nfail ? "repeated setup check failed\n" : "repeated setup check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
