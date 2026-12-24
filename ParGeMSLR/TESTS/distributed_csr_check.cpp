/* distributed CSR input: compare with the entries given, for both index bases, empty ranks and bad input */
#include "pargemslr.hpp"
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

using namespace pargemslr;

typedef std::vector<long int> LongVec;

/* starts[p] = first of n rows on rank p; kind 1 leaves even ranks empty, kind 2 gives all to the last rank */
static LongVec Partition(long int n, int np, int kind, int base)
{
   LongVec s(np + 1, 0);
   int owners = kind == 0 ? np : (kind == 1 ? np / 2 : 1);
   if(owners == 0) { owners = 1; kind = 2; }
   for(int p = 0, k = 0; p < np; p++)
   {
      bool owner = kind == 0 || (kind == 1 && p % 2 == 1) || (kind == 2 && p == np - 1);
      s[p + 1] = s[p] + (owner ? n / owners + (k < n % owners) : 0);
      if(owner) k++;
   }
   for(long int &v : s) v += base;
   return s;
}

template <typename T>
static bool Matches(ParallelCsrMatrixClass<T> &A, const std::map<std::pair<long int, long int>, double> &want,
                    long int m, long int n, long int row0, long int col0, int nrows, int ncols)
{
   if(A.GetNumRowsGlobal() != m || A.GetNumColsGlobal() != n || A.GetRowStartGlobal() != row0 ||
      A.GetColStartGlobal() != col0 || A.GetNumRowsLocal() != nrows || A.GetNumColsLocal() != ncols) return false;
   CsrMatrixClass<T> &D = A.GetDiagMat(), &F = A.GetOffdMat();
   vector_long &map = A.GetOffdMap();
   for(int k = 0; k < map.GetLengthLocal(); k++)
   {
      if(k > 0 && map[k - 1] >= map[k]) return false;
      if(map[k] >= col0 && map[k] < col0 + ncols) return false;
   }
   if(D.GetNumRowsLocal() != nrows || F.GetNumRowsLocal() != nrows || F.GetNumColsLocal() != map.GetLengthLocal()) return false;
   std::map<std::pair<long int, long int>, double> left = want;
   for(int i = 0; i < nrows; i++)
   {
      for(int part = 0; part < 2; part++)
      {
         CsrMatrixClass<T> &C = part == 0 ? D : F;
         for(int p = C.GetI()[i]; p < C.GetI()[i + 1]; p++)
         {
            auto it = left.find(std::make_pair(row0 + i, part == 0 ? col0 + C.GetJ()[p] : map[C.GetJ()[p]]));
            if(it == left.end() || C.GetData()[p] != T(it->second)) return false;
            left.erase(it);
         }
      }
   }
   return left.empty();
}

template <typename T>
static int CheckType(const char *type, int np, int myid, MPI_Comm comm, parallel_log &parlog)
{
   int nfail = 0;
   const long int sizes[][2] = {{0, 0}, {1, 1}, {3, 3}, {50, 50}, {50, 17}, {5, 40}};
   for(const auto &size : sizes)
   {
      const long int m = size[0], n = size[1];
      for(int base = 0; base < 2; base++)
      for(int ptr_base = 0; ptr_base <= base; ptr_base++)
      for(int kind = 0; kind < 3; kind++)
      for(int ncopies = 1; ncopies <= 2; ncopies++)
      {
         LongVec rows = Partition(m, np, kind, base), cols = m == n ? rows : Partition(n, np, 0, base);
         LongVec I(1, ptr_base), J;
         std::vector<T> V;
         std::map<std::pair<long int, long int>, double> want;
         for(long int i = rows[myid] - base; i < rows[myid + 1] - base; i++)
         {
            for(int c = 0; c < ncopies; c++)
            {
               for(long int k = 0; k < n; k++)
               {
                  long int j = (k * 3 + i) % n;
                  if((i * 5 + j) % 4 != 0 || i % 7 == 6) continue;
                  double v = (double)(i * n + j + 1) * (c + 1);
                  want[std::make_pair(i, j)] += v;
                  J.push_back(j + base);
                  V.push_back(T(v));
               }
            }
            I.push_back(ptr_base + (long int)J.size());
         }
         ParallelCsrMatrixClass<T> A;
         int err = m == n ? A.ReadFromDistributedCSR(rows.data(), base, I.data(), J.data(), V.data(), parlog) :
                            A.ReadFromDistributedCSR(rows.data(), cols.data(), base, I.data(), J.data(), V.data(), parlog);
         if(err != PARGEMSLR_SUCCESS || !Matches(A, want, m, n, rows[myid] - base, cols[myid] - base,
                                                 (int)(rows[myid + 1] - rows[myid]), (int)(cols[myid + 1] - cols[myid])))
         {
            std::fprintf(stderr, "%s %ld x %ld base %d/%d kind %d copies %d rank %d: error %d or wrong matrix\n",
                         type, m, n, base, ptr_base, kind, ncopies, myid, err);
            nfail++;
         }
      }
   }

   /* bad input on the last rank only: the same error everywhere, and the matrix keeps its old content */
   const int n = 4 * np, last = myid == np - 1;
   LongVec good_rows = Partition(n, np, 0, 1);
   ParallelCsrMatrixClass<T> A;
   for(int bad = 0; bad < 10; bad++)
   {
      LongVec rows = good_rows, I = {1, 2, 3, 4, 5}, J = {1, 2, 3, 4};
      std::vector<T> V(4, T(1.0));
      const T *values = V.data();
      const long int *rowptr = I.data();
      int base = 1;
      if(last)
      {
         switch(bad)
         {
            case 1: J[2] = 0; break;
            case 2: J[2] = n + 1; break;
            case 3: I[2] = 1; break;
            case 4: for(long int &v : I) v += 1; break;
            case 5: values = NULL; break;
            case 6: rowptr = NULL; break;
            case 7: rows[0] = 0; break;
            case 8: rows[np] = rows[np - 1] - 1; break;
            case 9: base = 2; break;
         }
      }
      int err = A.ReadFromDistributedCSR(rows.data(), base, rowptr, J.data(), values, parlog);
      bool ok = bad == 0 ? err == PARGEMSLR_SUCCESS : err == PARGEMSLR_ERROR_INVALED_PARAM;
      if(!ok || A.GetNumRowsGlobal() != n || A.GetDiagMat().GetNumNonzeros() + A.GetOffdMat().GetNumNonzeros() != 4)
      {
         std::fprintf(stderr, "%s bad input %d rank %d: returned %d\n", type, bad, myid, err);
         nfail++;
      }
   }
   if(np > 1)
   {
      /* ranks do not agree on the partition */
      LongVec rows = good_rows, I(n + 1, 1), J(1);
      std::vector<T> V(1);
      if(last) rows[1]++;
      if(A.ReadFromDistributedCSR(rows.data(), 1, I.data(), J.data(), V.data(), parlog) == PARGEMSLR_SUCCESS)
      {
         std::fprintf(stderr, "%s different partitions accepted on rank %d\n", type, myid);
         nfail++;
      }
   }

   /* the matrix can be used: y = A * 1 */
   ParallelVectorClass<T> x, y;
   A.SetupMatvec();
   A.SetupVectorPtrStr(x);
   A.SetupVectorPtrStr(y);
   x.Setup(4, true, parlog);
   y.Setup(4, true, parlog);
   x.Fill(T(1.0));
   A.MatVec('N', T(1.0), x, T(0.0), y);
   for(int i = 0; i < 4; i++)
   {
      if(y.GetData()[i] != T(1.0))
      {
         std::fprintf(stderr, "%s matvec rank %d row %d\n", type, myid, i);
         nfail++;
      }
   }
   int total = 0;
   MPI_Allreduce(&nfail, &total, 1, MPI_INT, MPI_SUM, comm);
   return total;
}

int main(int argc, char **argv)
{
   int err = PargemslrInit(&argc, &argv);
   if(err != PARGEMSLR_SUCCESS)
   {
      return err;
   }
   int nfail = 0;
   {
      parallel_log parlog;
      MPI_Comm comm;
      int np, myid;
      parlog.GetMpiInfo(np, myid, comm);
      nfail += CheckType<float>("float", np, myid, comm, parlog);
      nfail += CheckType<double>("double", np, myid, comm, parlog);
      nfail += CheckType<complexs>("complexs", np, myid, comm, parlog);
      nfail += CheckType<complexd>("complexd", np, myid, comm, parlog);
      if(nfail == 0 && myid == 0)
      {
         std::printf("Distributed CSR check passed\n");
      }
   }
   PargemslrFinalize();
   return nfail == 0 ? 0 : 1;
}
