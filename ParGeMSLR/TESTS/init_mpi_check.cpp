/* PargemslrInitMpi and PargemslrFinalizeMpi leave no communicator behind, in any order */
#include "pargemslr.hpp"
#include "pargemslr_c.h"
#include <cstdio>

using namespace pargemslr;

static int nlive = 0;

extern "C" int MPI_Comm_dup(MPI_Comm comm, MPI_Comm *newcomm)
{
   nlive++;
   return PMPI_Comm_dup(comm, newcomm);
}

extern "C" int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm *newcomm)
{
   nlive++;
   return PMPI_Comm_split(comm, color, key, newcomm);
}

extern "C" int MPI_Comm_free(MPI_Comm *comm)
{
   nlive--;
   return PMPI_Comm_free(comm);
}

int main(int argc, char **argv)
{
   int nfail = 0, np, myid;
   auto Check = [&](bool ok, const char *what)
   {
      if(!ok)
      {
         nfail++;
         printf("FAIL %s\n", what);
      }
   };

   MPI_Init(&argc, &argv);
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   for(int round = 0; round < 3; round++)
   {
      Check(PargemslrInitMpi(MPI_COMM_WORLD) == PARGEMSLR_SUCCESS && nlive == 2, "first init");
      MPI_Comm *gcomm = parallel_log::_gcomm, *lcomm = parallel_log::_lcomm;
      Check(PargemslrInitMpi(MPI_COMM_SELF) == PARGEMSLR_ERROR_DOUBLE_INIT_FREE && nlive == 2, "second init");
      Check(parallel_log::_gcomm == gcomm && parallel_log::_lcomm == lcomm && parallel_log::_gsize == np && parallel_log::_grank == myid, "the first communicator stays");
      Check(PargemslrLibraryInit(MPI_COMM_WORLD, 1) == PARGEMSLR_C_SUCCESS && nlive == 2, "init of the C interface after PargemslrInitMpi");
      Check(PargemslrFinalizeMpi() == PARGEMSLR_SUCCESS && nlive == 0 && parallel_log::_gcomm == NULL, "finalize");
      Check(PargemslrFinalizeMpi() == PARGEMSLR_ERROR_DOUBLE_INIT_FREE && nlive == 0, "second finalize");

      Check(PargemslrLibraryInit(MPI_COMM_WORLD, 1) == PARGEMSLR_C_SUCCESS && nlive == 2, "init of the C interface");
      Check(PargemslrInitMpi(MPI_COMM_WORLD) == PARGEMSLR_ERROR_DOUBLE_INIT_FREE && nlive == 2, "PargemslrInitMpi after the C interface");
      Check(PargemslrLibraryFinalize() == PARGEMSLR_C_SUCCESS && nlive == 0, "finalize of the C interface");

      Check(PargemslrInitMpi(MPI_COMM_SELF) == PARGEMSLR_SUCCESS && parallel_log::_gsize == 1, "init with another communicator");
      PargemslrFinalizeMpi();
   }

   int all;
   MPI_Allreduce(&nfail, &all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   if(myid == 0) printf("%s\n", all ? "init checks failed" : "init checks passed");
   MPI_Finalize();
   return all != 0;
}
