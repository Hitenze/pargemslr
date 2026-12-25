/* solves on split and reordered communicators must match the solve where that communicator is the global one */
#include "pargemslr.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pargemslr;

static int nfail = 0;

template <typename T>
static std::vector<T> Run(MPI_Comm comm, int problem, int global_precond, int partition, int levels, int lowrank)
{
   typedef ParallelCsrMatrixClass<T>                                                    Matrix;
   typedef ParallelVectorClass<T>                                                       Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T>                                       Precond;
   typedef FlexGmresClass<Matrix, Vector, T>                                            Fgmres;

   parallel_log parlog(comm);
   int np;
   MPI_Comm_size(comm, &np);
   Matrix A;
   A.Laplacian(8, 8 + problem, 8, 1, 1, np, 0.1, 0.2, 0.3, 0.05, parlog);
   const int n = A.GetNumRowsLocal();
   Vector x, b;
   x.Setup(n, true, parlog);
   b.Setup(n, true, parlog);
   for(int i = 0; i < n; i++) b[i] = T(1.0 + i % 7);
   x.Fill(T(0.0));

   Precond precond;
   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   precond.SetWithParameterArray(params);
   precond.SetMatrix(A);
   precond.SetPrintOption(-1);
   precond.SetNumLevels(levels);
   precond.SetGlobalPrecondOption(global_precond);
   precond.SetPartitionOption(partition);
   precond.SetLowRankOptionTopLevel(lowrank);
   precond.SetLowRankOptionOtherLevels(lowrank);

   Fgmres fgmres;
   fgmres.SetWithParameterArray(params);
   fgmres.SetMatrix(A);
   fgmres.SetPreconditioner(precond);
   fgmres.SetPrintOption(-1);
   fgmres.SetMaxNumberIterations(30);
   fgmres.SetTolerance(1e-05);
   pargemslr_global::_mersenne_twister_engine.seed(0);
   const bool ok = fgmres.Setup(x, b) == PARGEMSLR_SUCCESS && fgmres.Solve(x, b) == PARGEMSLR_SUCCESS;
   std::vector<T> result(x.GetData(), x.GetData() + n);
   result.push_back(T(ok ? 1.0 : 0.0));
   result.push_back(T(fgmres.GetNumberIterations()));
   result.push_back(T(precond.GetNumNonzeros()));
   return result;
}

template <typename T>
static void CheckAll(const char *type, MPI_Comm comm, const char *split, int problem)
{
   int myid, np;
   MPI_Comm_rank(comm, &myid);
   MPI_Comm_size(comm, &np);
   for(int global_precond : {(int)kGemslrGlobalPrecondBJ, (int)kGemslrGlobalPrecondESMSLR, (int)kGemslrGlobalPrecondGeMSLR})
   {
      for(int partition : {(int)kGemslrPartitionRKway, (int)kGemslrPartitionND})
      for(int levels : {2, 4})
      {
         for(int lowrank : {(int)kGemslrLowrankThickRestart, (int)kGemslrLowrankNoRestart, (int)kGemslrLowrankSubspaceIteration})
         {
            /* with comm as the global communicator, as the C interface does */
            MPI_Comm *gcomm = parallel_log::_gcomm;
            const int grank = parallel_log::_grank, gsize = parallel_log::_gsize;
            parallel_log::_gcomm = &comm;
            parallel_log::_grank = myid;
            parallel_log::_gsize = np;
            const std::vector<T> expected = Run<T>(comm, problem, global_precond, partition, levels, lowrank);
            parallel_log::_gcomm = gcomm;
            parallel_log::_grank = grank;
            parallel_log::_gsize = gsize;

            const std::vector<T> result = Run<T>(comm, problem, global_precond, partition, levels, lowrank);
            int ok = expected[expected.size() - 3] == T(1.0) && expected.size() == result.size()
                     && !std::memcmp(expected.data(), result.data(), expected.size() * sizeof(T)), all_ok;
            MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
            if(!all_ok)
            {
               nfail++;
               if(myid == 0) printf("FAIL %s, %s, group %d, global %d, partition %d, %d levels, low rank %d\n", type, split, problem, global_precond, partition, levels, lowrank);
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      int np, myid;
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      MPI_Comm_rank(MPI_COMM_WORLD, &myid);
      const char *splits[3] = {"reversed", "even and odd ranks", "last rank alone"};
      const int colors[3] = {0, myid % 2, myid == np - 1};
      for(int i = 0; i < 3; i++)
      {
         MPI_Comm comm;
         MPI_Comm_split(MPI_COMM_WORLD, colors[i], np - myid, &comm);
         CheckAll<double>("double", comm, splits[i], colors[i]);
         CheckAll<complexs>("complex float", comm, splits[i], colors[i]);
         MPI_Comm_free(&comm);
      }
      MPI_Allreduce(MPI_IN_PLACE, &nfail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      if(myid == 0) printf(nfail ? "sub communicator check failed\n" : "sub communicator check passed\n");
   }
   PargemslrFinalize();
   return nfail != 0;
}
