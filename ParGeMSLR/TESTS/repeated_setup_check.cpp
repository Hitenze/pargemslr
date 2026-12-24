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

   /* one setup and solve, another matrix or Clear allow a new setup. Clear keeps the options of the ILU and of the last level. */
   Matrix A2(A);
   auto apply = [&](Precond &precond, Matrix &matrix, bool clear, int global_precond, int partition)
   {
      if(clear) precond.Clear();
      precond.SetMatrix(matrix);
      precond.SetPrintOption(-1);
      precond.SetNumLevels(5);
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
      if(PargemslrIsComplex<T>::value && (c_solve == kGemslrCSolveILUK || c_solve == kGemslrCSolveBJILUK)) continue;
      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = c_solve;
      for(const int *second : options)
      {
         Precond fresh;
         fresh.SetWithParameterArray(params);
         const std::vector<T> expected = apply(fresh, A, true, second[0], second[1]);
         for(const int *first : options)
         {
            for(bool clear : {true, false})
            {
               Precond used;
               used.SetWithParameterArray(params);
               apply(used, A2, true, first[0], first[1]);
               const std::vector<T> result = apply(used, A, clear, second[0], second[1]);
               int ok = expected[n] == T(1.0) && !std::memcmp(expected.data(), result.data(), expected.size() * sizeof(T)), all_ok;
               MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
               if(!all_ok)
               {
                  nfail++;
                  if(parallel_log::_grank == 0) printf("FAIL %s, C solve %d, setup %d %d after %d %d, clear %d\n", type, c_solve, second[0], second[1], first[0], first[1], clear);
               }
            }
         }
      }
   }
}

template <typename T>
static void CheckSequential(const char *type)
{
   typedef CsrMatrixClass<T>                          Matrix;
   typedef SequentialVectorClass<T>                   Vector;
   typedef GemslrClass<Matrix, Vector, T>             Precond;

   Matrix A, B;
   A.Laplacian(9, 9, 9, 0.1, 0.2, 0.3, 0.05);
   B.Laplacian(10, 10, 5, 0.1, 0.2, 0.3, 0.05);
   auto apply = [](Precond &precond, Matrix &matrix, int partition, int levels)
   {
      const int n = matrix.GetNumRowsLocal();
      Vector x, b;
      x.Setup(n, true);
      b.Setup(n, true);
      for(int i = 0; i < n; i++) b[i] = T(1.0 + i % 7);
      precond.SetMatrix(matrix);
      precond.SetPrintOption(-1);
      precond.SetPartitionOption(partition);
      precond.SetNumLevels(levels);
      pargemslr_global::_mersenne_twister_engine.seed(0);
      const bool ok = precond.Setup(x, b) == PARGEMSLR_SUCCESS && precond.Solve(x, b) == PARGEMSLR_SUCCESS;
      std::vector<T> result(x.GetData(), x.GetData() + n);
      result.push_back(T(ok ? 1.0 : 0.0));
      return result;
   };
   for(int partition : {(int)kGemslrPartitionRKway, (int)kGemslrPartitionND})
   {
      for(int levels : {1, 2, 5})
      {
         Precond fresh, used;
         const std::vector<T> expected = apply(fresh, A, partition, levels);
         apply(used, B, kGemslrPartitionRKway, 4);
         const std::vector<T> result = apply(used, A, partition, levels);
         if(expected.back() != T(1.0) || std::memcmp(expected.data(), result.data(), expected.size() * sizeof(T)))
         {
            nfail++;
            printf("FAIL sequential %s, partition %d, %d levels\n", type, partition, levels);
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      parallel_log parlog;
      if(parallel_log::_grank == 0)
      {
         CheckSequential<double>("double");
         CheckSequential<complexs>("complex float");
      }
      MPI_Bcast(&nfail, 1, MPI_INT, 0, MPI_COMM_WORLD);
      CheckAll<double>("double", parlog);
      CheckAll<complexs>("complex float", parlog);
      if(parallel_log::_grank == 0) printf(nfail ? "repeated setup check failed\n" : "repeated setup check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
