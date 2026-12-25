#include "pargemslr.hpp"
#include <cstdio>
#include <vector>
using namespace pargemslr;

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   {
      const long int n = 1000;
      const int      np = parallel_log::_gsize, me = parallel_log::_grank;
      std::vector<long int> row_starts(np + 1), ptr(1, 0), cols;
      std::vector<double>   vals;

      for(int r = 0 ; r <= np ; r ++)
      {
         row_starts[r] = n * r / np;
      }
      for(long int i = row_starts[me] ; i < row_starts[me+1] ; i ++)
      {
         if(i > 0)     { cols.push_back(i - 1); vals.push_back(-1.0); }
         cols.push_back(i);
         vals.push_back(2.0);
         if(i < n - 1) { cols.push_back(i + 1); vals.push_back(-1.0); }
         ptr.push_back(cols.size());
      }

      parallel_log comm;
      ParallelCsrMatrixClass<double> A;
      int err = A.ReadFromDistributedCSR(row_starts.data(), 0, ptr.data(),
                                         cols.data(), vals.data(), comm);
      if(err == PARGEMSLR_SUCCESS && me == 0)
      {
         printf("order %ld\n", A.GetNumRowsGlobal());
      }
   }
   PargemslrFinalize();
   return 0;
}
