/* parallel Matrix Market reader: compare with ReadFromSingleMMFile, odd files, damaged files */
#include "pargemslr.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace pargemslr;

static MPI_Comm comm;
static int np, myid;
static char name[64];

static void WriteFile(const std::string &text)
{
   if(myid == 0)
   {
      FILE *f = std::fopen(name, "wb");
      if(f == NULL || std::fwrite(text.data(), 1, text.size(), f) != text.size()) MPI_Abort(comm, 1);
      std::fclose(f);
   }
   MPI_Barrier(comm);
}

static bool AllTrue(bool ok)
{
   int in = ok, out = 0;
   MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_MIN, comm);
   return out != 0;
}

template <typename T>
static bool SameCsr(CsrMatrixClass<T> &A, CsrMatrixClass<T> &B)
{
   int n = A.GetNumRowsLocal(), nnz = A.GetNumNonzeros();
   if(n != B.GetNumRowsLocal() || A.GetNumColsLocal() != B.GetNumColsLocal() || nnz != B.GetNumNonzeros()) return false;
   return std::memcmp(A.GetI(), B.GetI(), (n + 1) * sizeof(int)) == 0 &&
          (nnz == 0 || (std::memcmp(A.GetJ(), B.GetJ(), nnz * sizeof(int)) == 0 &&
                        std::memcmp(A.GetData(), B.GetData(), nnz * sizeof(T)) == 0));
}

/* bitwise, with the order of the entries */
template <typename T>
static bool SameMatrix(ParallelCsrMatrixClass<T> &A, ParallelCsrMatrixClass<T> &B)
{
   bool same = A.GetNumRowsGlobal() == B.GetNumRowsGlobal() && A.GetNumColsGlobal() == B.GetNumColsGlobal() &&
               A.GetNumRowsLocal() == B.GetNumRowsLocal() && A.GetNumColsLocal() == B.GetNumColsLocal() &&
               A.GetRowStartGlobal() == B.GetRowStartGlobal() && A.GetColStartGlobal() == B.GetColStartGlobal() &&
               A.GetOffdMap().GetLengthLocal() == B.GetOffdMap().GetLengthLocal();
   for(int i = 0; same && i < A.GetOffdMap().GetLengthLocal(); i++)
   {
      same = A.GetOffdMap()[i] == B.GetOffdMap()[i];
   }
   return AllTrue(same && SameCsr(A.GetDiagMat(), B.GetDiagMat()) && SameCsr(A.GetOffdMat(), B.GetOffdMat()));
}

template <typename T>
static int Compare(const char *what, const std::string &text, int base, parallel_log &parlog)
{
   ParallelCsrMatrixClass<T> A, B;
   WriteFile(text);
   int erra = A.ReadFromSingleMMFile(name, base, parlog);
   int errb = B.ReadFromSingleMMFileParallel(name, base, parlog);
   if(!AllTrue(erra == PARGEMSLR_SUCCESS && errb == PARGEMSLR_SUCCESS) || !SameMatrix(A, B))
   {
      if(myid == 0) std::fprintf(stderr, "%s: errors %d %d or different matrices\n", what, erra, errb);
      return 1;
   }
   return 0;
}

static std::string MakeFile(int n, const char *field, const char *symmetry, int base, const char *newline, bool last_newline)
{
   std::string head = std::string("%%MatrixMarket matrix coordinate ") + field + " " + symmetry + newline + "% comment" + newline, body;
   char line[200];
   int nnz = 0;
   for(int k = 0; k < 6 * n; k++)
   {
      int i = (k * 13 + k / 7) % n, j = (k * 5 + 3) % n;
      if(k < n) i = j = k;
      if(std::strcmp(symmetry, "general") != 0 && i < j) std::swap(i, j);
      if(std::strcmp(symmetry, "skew-symmetric") == 0 && i == j) continue;
      if(std::strcmp(field, "complex") == 0) std::snprintf(line, sizeof(line), "%d %d %.17g %.9e", i + base, j + base, 1.0 / (k + 3), -0.7 * k);
      else if(std::strcmp(field, "integer") == 0) std::snprintf(line, sizeof(line), "%d %d %d", i + base, j + base, k - 20);
      else std::snprintf(line, sizeof(line), "%d\t%d  %.17g ", i + base, j + base, (k % 2 ? -1.0 : 1e-5) / (k + 3));
      body += line;
      body += newline;
      nnz++;
   }
   if(!last_newline && nnz > 0) body.resize(body.size() - std::strlen(newline));
   std::snprintf(line, sizeof(line), "%d %d %d%s", n, n, nnz, newline);
   return head + line + body;
}

template <typename T>
static int CheckGood(const char *type, bool is_complex, parallel_log &parlog)
{
   int nfail = 0;
   const int sizes[] = {1, 2, 5, 60};
   const char *fields[] = {"real", "integer", "complex"};
   const char *symmetries[] = {"general", "symmetric"};
   for(int n : sizes)
   for(const char *field : fields)
   for(const char *symmetry : symmetries)
   for(int k = 0; k < 4; k++)
   {
      if(!is_complex && std::strcmp(field, "complex") == 0) continue;
      std::string what = std::string(type) + " " + field + " " + symmetry + " " + std::to_string(n);
      nfail += Compare<T>(what.c_str(), MakeFile(n, field, symmetry, k % 2, k < 2 ? "\n" : "\r\n", k != 1), k % 2, parlog);
   }
   for(const char *symmetry : {"hermitian", "skew-symmetric"})
   {
      for(const char *field : fields)
      {
         if(!is_complex && std::strcmp(field, "complex") == 0) continue;
         nfail += Compare<T>((std::string(type) + " " + field + " " + symmetry).c_str(), MakeFile(60, field, symmetry, 1, "\n", true), 1, parlog);
      }
   }
   return nfail;
}

static int CheckSkew(parallel_log &parlog)
{
   /* A = [0 -2-3i; 2+3i 0] */
   WriteFile("%%MatrixMarket matrix coordinate complex skew-symmetric\n2 2 1\n2 1 2 3\n");
   ParallelCsrMatrixClass<complexd> A;
   ParallelVectorClass<complexd> x, y;
   bool ok = A.ReadFromSingleMMFileParallel(name, 1, parlog) == PARGEMSLR_SUCCESS;
   if(ok)
   {
      int n = A.GetNumRowsLocal();
      A.SetupMatvec();
      A.SetupVectorPtrStr(x);
      A.SetupVectorPtrStr(y);
      x.Setup(n, true, parlog);
      y.Setup(n, true, parlog);
      x.Fill(complexd(1.0, 0.0));
      A.MatVec('N', complexd(1.0), x, complexd(0.0), y);
      for(int i = 0; i < n; i++)
      {
         double s = A.GetRowStartGlobal() + i == 0 ? -1.0 : 1.0;
         ok = ok && y.GetData()[i] == complexd(2.0 * s, 3.0 * s);
      }
   }
   WriteFile("%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 2\n");
   ParallelCsrMatrixClass<double> B;
   ok = ok && B.ReadFromSingleMMFileParallel(name, 1, parlog) == PARGEMSLR_SUCCESS;
   for(int part = 0; ok && part < 2; part++)
   {
      CsrMatrixClass<double> &C = part == 0 ? B.GetDiagMat() : B.GetOffdMat();
      for(int i = 0; i < B.GetNumRowsLocal(); i++)
      {
         for(int p = C.GetI()[i]; p < C.GetI()[i + 1]; p++) ok = ok && C.GetData()[p] == (B.GetRowStartGlobal() + i == 0 ? -2.0 : 2.0);
      }
   }
   long int nnz = B.GetDiagMat().GetNumNonzeros() + B.GetOffdMat().GetNumNonzeros(), total = 0;
   MPI_Allreduce(&nnz, &total, 1, MPI_LONG, MPI_SUM, comm);
   if(!AllTrue(ok && total == 2))
   {
      if(myid == 0) std::fprintf(stderr, "skew-symmetric\n");
      return 1;
   }
   return 0;
}

static int CheckOdd(parallel_log &parlog)
{
   int nfail = 0;
   const std::string head = "%%MatrixMarket matrix coordinate real general\n";
   nfail += Compare<double>("no entries", head + "9 9 0\n", 1, parlog);
   nfail += Compare<double>("no entries, no newline", head + "9 9 0", 1, parlog);
   nfail += Compare<double>("empty matrix", head + "0 0 0\n", 1, parlog);
   nfail += Compare<double>("empty lines", head + "3 3 3\n\n1 1 1\n   \n\n2 2 2\n3 3 3\n\n\n\n", 1, parlog);
   nfail += Compare<double>("one long line", head + "3 3 2\n1 1 1\n2 " + std::string(200000, ' ') + "2 2" + std::string(200000, ' ') + "\n", 1, parlog);
   nfail += Compare<double>("no space before the sign", head + "3 3 2\n1 1-1.5\n3 2+2\n", 1, parlog);
   nfail += Compare<double>("rows in one block", head + "8 8 4\n8 1 1\n8 2 2\n8 1 3\n8 8 4\n", 1, parlog);
   nfail += Compare<double>("rectangular", head + "8 16 4\n8 1 1\n1 16 2\n3 9 3\n8 8 4\n", 1, parlog);
   nfail += Compare<double>("wide", head + "3 11 3\n1 11 1\n2 4 2\n3 9 3\n", 1, parlog);
   nfail += Compare<double>("tall", head + "11 3 3\n11 1 1\n4 2 2\n9 3 3\n", 1, parlog);
   nfail += Compare<double>("long comments", "%%MatrixMarket matrix coordinate real general" + std::string(3000, ' ') + "\n%" + std::string(5000, 'c') + "\n%" + std::string(1500, '1') + "\n%\n2 2 1\n1 2 3\n", 1, parlog);
   nfail += Compare<double>("comments after an empty line", head + "\n% a\n\n  \n% b\n2 2 1\n1 2 3\n", 1, parlog);
   nfail += Compare<double>("upper case", "%%MatrixMarket MATRIX Coordinate REAL General\n2 2 1\n1 2 0x1p-3\n", 1, parlog);
   return nfail;
}

static int CheckDamaged(parallel_log &parlog)
{
   int nfail = 0;
   const std::string head = "%%MatrixMarket matrix coordinate real general\n", five = "1 1 1\n2 2 2\n3 3 3\n4 4 4\n5 5 5\n";
   const std::string bad[] = {
      "", "\n", "%%MatrixMarket", "hello\n" + five, std::string(10000, 'x'), std::string(100, '\0'),
      "%%MatrixMarket matrix array real general\n1 1\n1\n",
      "%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 1\n",
      "%%MatrixMarket matrix coordinate complex general\n2 2 1\n1 1 1 1\n",
      "%%MatrixMarket matrix coordinate real other\n2 2 1\n1 1 1\n",
      "%%MatrixMarket " + std::string(5000, 'a') + " coordinate real general\n2 2 1\n1 1 1\n",
      "%%MatrixMarket matrix coordinate real symmetric\n2 3 1\n2 1 1\n",
      head, head + "% only comments\n", head + "5 5\n" + five, head + "5 5 x\n" + five, head + "-5 5 5\n" + five, head + "5 5 5.5\n" + five, head + "5 5 5" + std::string(1, '\0') + "\n" + five,
      head + "5 5 6\n" + five, head + "5 5 4\n" + five, head + "5 5 99999999999999999999\n" + five, head + "5 5 900000000000000000\n" + five,
      head + "9000000000000000000 9000000000000000000 5\n" + five,
      head + "4 5 5\n" + five, head + "5 4 5\n" + five, head + "5 5 5\n1 1 1\n2 2 2\n3 3 3\n4 4 4\n0 5 5\n", head + "5 5 5\n1 1 1\n2 2 2\n3 3 3\n4 4 4\n5 -5 5\n",
      head + "5 5 5\n1 1 1\n2 2 2\n3 3\n4 4 4\n5 5 5\n", head + "5 5 5\n1 1 1\n2 2 2\n3 3 3 3\n4 4 4\n5 5 5\n", head + "5 5 5\n1 1 1\n2 2 2\n3 3 x\n4 4 4\n5 5 5\n",
      head + "5 5 5\n1 1 1\n2 2 2\n3 3 3\n4 4 4\n5 5", head + "5 5 5\n1 1 1\n2 2.5 2\n3 3 3\n4 4 4\n5 5 5\n", head + "5 5 5\n1 1 1\n% comment\n2 2 2\n3 3 3\n4 4 4\n5 5 5\n",
      head + "5 5 5\n1 1 1\n2 2 2\n3 3 3\n4 4 4\n-9223372036854775808 5 5\n",
      head + "5 5 5\n1 1 1\n2 2 2\n3 3 3\n4 4 4\n99999999999999999999 5 5\n",
      head + "2 2 1\n1 1 1" + std::string(5000000, ' ') + "\n" };
   for(const std::string &text : bad)
   {
      ParallelCsrMatrixClass<double> A;
      WriteFile(text);
      if(!AllTrue(A.ReadFromSingleMMFileParallel(name, 1, parlog) == PARGEMSLR_ERROR_IO_ERROR))
      {
         if(myid == 0) std::fprintf(stderr, "damaged file accepted: %s\n", text.substr(0, 120).c_str());
         nfail++;
      }
   }
   /* the header readers of ReadFromSingleMMFile */
   const std::string bad_header[] = {
      "%%MatrixMarket " + std::string(5000, 'a') + " coordinate real general\n2 2 1\n1 1 1\n", std::string(10000, 'x'),
      "%%MatrixMarket matrix coordinate real symmetric\n2 3 1\n2 1 1\n", head + "x\n", head + "\n\nx x x\n", head + "%" + std::string(5000, 'c') };
   for(const std::string &text : bad_header)
   {
      ParallelCsrMatrixClass<double> A;
      WriteFile(text);
      if(!AllTrue(A.ReadFromSingleMMFile(name, 1, parlog) == PARGEMSLR_ERROR_IO_ERROR))
      {
         if(myid == 0) std::fprintf(stderr, "damaged header accepted: %s\n", text.substr(0, 120).c_str());
         nfail++;
      }
   }
   WriteFile("%%MatrixMarket matrix coordinate real general\n%" + std::string(5000, 'c') + "\n3 1 2\n1 1 5\n3 1 7\n");
   vector_seq_double v;
   if(!AllTrue(v.ReadFromMMFile(name, 1) == PARGEMSLR_SUCCESS && v.GetLengthLocal() == 3 && v[0] == 5.0 && v[1] == 0.0 && v[2] == 7.0))
   {
      if(myid == 0) std::fprintf(stderr, "vector with a long comment\n");
      nfail++;
   }
   if(myid == 0) std::remove(name);
   MPI_Barrier(comm);
   ParallelCsrMatrixClass<double> A;
   if(!AllTrue(A.ReadFromSingleMMFileParallel(name, 1, parlog) == PARGEMSLR_ERROR_IO_ERROR)) nfail++;
   if(!AllTrue(A.ReadFromSingleMMFileParallel(".", 1, parlog) == PARGEMSLR_ERROR_IO_ERROR)) nfail++;
   return nfail;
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
      parlog.GetMpiInfo(np, myid, comm);
      /* tests with different np can run at the same time */
      std::snprintf(name, sizeof(name), "parallel_mm_reader_check_r%d.mtx", np);
      nfail += CheckGood<float>("float", false, parlog) + CheckGood<double>("double", false, parlog);
      nfail += CheckGood<complexs>("complexs", true, parlog) + CheckGood<complexd>("complexd", true, parlog);
      nfail += CheckSkew(parlog) + CheckOdd(parlog) + CheckDamaged(parlog);
      if(nfail == 0 && myid == 0)
      {
         std::printf("Parallel Matrix Market reader check passed\n");
      }
   }
   PargemslrFinalize();
   return nfail == 0 ? 0 : 1;
}
