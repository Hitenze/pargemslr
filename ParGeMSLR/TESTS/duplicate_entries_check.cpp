/* matrices with repeated (row, col) entries: COO to CSR, the Matrix Market reader and every host ILU */
#include "pargemslr.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace pargemslr;

struct Entry { int i, j; double v; };

/* nonsymmetric, diagonally dominant; every entry is split into up to 'copies' parts, more entries per row than columns */
static std::vector<Entry> MakeEntries(int n, int copies)
{
   std::vector<Entry> e;
   for(int c = 0; c < copies; c++)
   {
      for(int i = 0; i < n; i++)
      {
         for(int k = 0; k < n; k++)
         {
            int j = (k * 7 + c) % n;
            if(i != j && (i + 2 * j) % 3 == 0)
            {
               continue;
            }
            double v = (i == j) ? 2.0 * n + i : 1.0 / (1.0 + i + 2.0 * j);
            e.push_back({i, j, v * (c + 1.0)});
         }
      }
   }
   return e;
}

template <typename T>
static int SetCsr(int n, const std::vector<Entry> &e, CsrMatrixClass<T> &A)
{
   int err = A.Setup(n, n, (int)e.size());
   std::vector<int> pos(n + 1, 0);
   for(const Entry &x : e) pos[x.i + 1]++;
   for(int i = 0; i < n; i++) pos[i + 1] += pos[i];
   for(int i = 0; i <= n; i++) A.GetI()[i] = pos[i];
   for(const Entry &x : e)
   {
      A.GetJ()[pos[x.i]] = x.j;
      A.GetData()[pos[x.i]++] = T(x.v);
   }
   return err;
}

/* compare with the dense sum and require each (row, col) at most once */
template <typename T>
static bool SameAsDense(int n, const std::vector<Entry> &e, CsrMatrixClass<T> &A, double tol)
{
   std::vector<double> d(n * n, 0.0);
   std::vector<int> stored(n * n, 0), count(n * n, 0);
   for(const Entry &x : e) { d[x.i * n + x.j] += x.v; stored[x.i * n + x.j] = 1; }
   for(int i = 0; i < n; i++)
   {
      for(int p = A.GetI()[i]; p < A.GetI()[i + 1]; p++)
      {
         int k = i * n + A.GetJ()[p];
         count[k]++;
         if(!(PargemslrAbs(A.GetData()[p] - T(d[k])) <= tol)) return false;
      }
   }
   return stored == count && A.GetNumNonzeros() == A.GetI()[n];
}

template <typename T>
static int CheckIlu(const char *type, double tol)
{
   int nfail = 0;
   const int sizes[] = {1, 2, 5, 40};
   const int options[] = {kIluOptionILUT, kIluOptionILUT, kIluOptionILUK};
   const char *names[] = {"ILUT", "supernodal", "ILUK"};
   const int perms[] = {kIluReorderingNo, kIluReorderingRcm, kIluReorderingAmd, kIluReorderingNd, kIluReorderingDdpq};
   for(int n : sizes)
   {
      std::vector<Entry> e = MakeEntries(n, 3);
      for(int o = 0; o < 3; o++)
      {
         for(int perm : perms)
         {
            if(perm == kIluReorderingDdpq && o != 0) continue; /* only the row-based ILUT */
            CsrMatrixClass<T> A;
            SequentialVectorClass<T> x, b, xt;
            IluClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T> ilu;
            SetCsr(n, e, A);
            x.Setup(n, true); b.Setup(n, true); xt.Setup(n, true);
            for(int i = 0; i < n; i++) xt[i] = T(1.0 + i % 3);
            A.MatVec('N', T(1.0), xt, T(0.0), b);
            ilu.SetMatrix(A);
            ilu.SetOption(options[o]);
            ilu.SetSupernodalOption(o == 1 ? kIluSupernodalAlways : kIluSupernodalNever);
            ilu.SetPermutationOption(perm);
            ilu.SetDropTolerance(0.0);
            ilu.SetMaxNnzPerRow(n + 1);
            ilu.SetLevelOfFill(n);
            /* complete factors, so one solve gives the exact solution */
            int err = ilu.Setup(x, b);
            if(err == PARGEMSLR_SUCCESS) err = ilu.Solve(x, b);
            double diff = 0.0;
            for(int i = 0; i < n; i++)
            {
               double v = PargemslrAbs(x[i] - xt[i]);
               if(!(v <= diff)) diff = v;
            }
            if(err != PARGEMSLR_SUCCESS || !(diff <= tol))
            {
               std::fprintf(stderr, "%s %s n %d perm %d: error %d, difference %e\n", type, names[o], n, perm, err, diff);
               nfail++;
            }
         }
      }
   }
   return nfail;
}

/* partial ILUT: same Schur complement with and without the repeated entries added up */
template <typename T>
static int CheckPartialIlut(const char *type, double tol)
{
   const int n = 40, nB = 25, m = n - nB;
   std::vector<T> S[2];
   for(int merged = 0; merged < 2; merged++)
   {
      CsrMatrixClass<T> A;
      SequentialVectorClass<T> x, b;
      IluClass<CsrMatrixClass<T>, SequentialVectorClass<T>, T> ilu;
      SetCsr(n, MakeEntries(n, 3), A);
      if(merged) A.SumDuplicates();
      x.Setup(n, true); b.Setup(n, true);
      ilu.SetMatrix(A);
      ilu.SetOption(kIluOptionPartialILUT);
      ilu.SetPermutationOption(kIluReorderingNo);
      ilu.SetDropTolerance(0.0);
      ilu.SetDropToleranceEF(0.0);
      ilu.SetDropToleranceS(0.0);
      ilu.SetMaxNnzPerRow(n + 1);
      ilu.SetMaxNnzPerRowSPart(n + 1);
      ilu.SetNB(nB);
      if(ilu.Setup(x, b) != PARGEMSLR_SUCCESS)
      {
         std::fprintf(stderr, "%s partial ILUT setup failed\n", type);
         return 1;
      }
      S[merged].assign(m * m, T(0.0));
      CsrMatrixClass<T> &C = ilu.GetS();
      for(int i = 0; i < m; i++)
      {
         for(int p = C.GetI()[i]; p < C.GetI()[i + 1]; p++) S[merged][i * m + C.GetJ()[p]] += C.GetData()[p];
      }
   }
   for(int k = 0; k < m * m; k++)
   {
      if(!(PargemslrAbs(S[0][k] - S[1][k]) <= tol))
      {
         std::fprintf(stderr, "%s partial ILUT Schur complement differs\n", type);
         return 1;
      }
   }
   return 0;
}

template <typename T>
static int CheckMatrix(const char *type, double tol)
{
   int nfail = 0;
   for(int copies = 1; copies <= 3; copies++)
   {
      const int n = 30;
      std::vector<Entry> e = MakeEntries(n, copies);
      CooMatrixClass<T> coo;
      CsrMatrixClass<T> A, B;
      coo.Setup(n, n, (int)e.size());
      for(const Entry &x : e) coo.PushBack(x.i, x.j, T(x.v));
      coo.SetNumNonzeros();
      if(coo.ToCsr(kMemoryHost, A) != PARGEMSLR_SUCCESS || !SameAsDense(n, e, A, tol))
      {
         std::fprintf(stderr, "%s COO to CSR, %d copies\n", type, copies);
         nfail++;
      }
      /* without repeated entries nothing may move */
      SetCsr(n, e, B);
      if(copies == 1)
      {
         for(size_t p = 0; p < e.size(); p++)
         {
            if(A.GetJ()[p] != B.GetJ()[p] || A.GetData()[p] != B.GetData()[p])
            {
               std::fprintf(stderr, "%s entry %d changed\n", type, (int)p);
               nfail++;
               break;
            }
         }
      }
      if(B.SumDuplicates() != PARGEMSLR_SUCCESS || !SameAsDense(n, e, B, tol))
      {
         std::fprintf(stderr, "%s SumDuplicates, %d copies\n", type, copies);
         nfail++;
      }
   }
   return nfail;
}

static int CheckReader()
{
   const char *name = "duplicate_entries_check.mtx";
   int nfail = 0;
   FILE *f = std::fopen(name, "w");
   if(f == NULL) return 1;
   std::fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n2 2 5\n1 1 1.0\n1 2 5.0\n2 2 3.0\n1 1 2.5\n2 2 -3.0\n");
   std::fclose(f);
   matrix_csr_double A;
   const std::vector<Entry> e = {{0, 0, 3.5}, {0, 1, 5.0}, {1, 1, 0.0}};
   if(A.ReadFromMMFile(name, 1) != PARGEMSLR_SUCCESS || !SameAsDense(2, e, A, 0.0))
   {
      std::fprintf(stderr, "Reader did not add up repeated entries\n");
      nfail++;
   }
#ifndef PARGEMSLR_DEBUG
   /* the debug build stops at a bad index */
   const char *bad[] = {"3 1", "1 3", "0 1", "1 0", "-4 1"};
   for(const char *ij : bad)
   {
      f = std::fopen(name, "w");
      if(f == NULL) return 1;
      std::fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 1.0\n%s 2.0\n", ij);
      std::fclose(f);
      matrix_csr_double B;
      if(B.ReadFromMMFile(name, 1) == PARGEMSLR_SUCCESS)
      {
         std::fprintf(stderr, "Reader accepted index %s of a 2 x 2 matrix\n", ij);
         nfail++;
      }
   }
#endif
   std::remove(name);
   return nfail;
}

int main(int argc, char **argv)
{
   int err = PargemslrInit(&argc, &argv);
   if(err != PARGEMSLR_SUCCESS)
   {
      return err;
   }
   int nfail = CheckReader();
   nfail += CheckMatrix<float>("float", 1e-3) + CheckMatrix<double>("double", 1e-12);
   nfail += CheckMatrix<complexs>("complexs", 1e-3) + CheckMatrix<complexd>("complexd", 1e-12);
   nfail += CheckIlu<float>("float", 1e-4) + CheckIlu<double>("double", 1e-12);
   nfail += CheckIlu<complexs>("complexs", 1e-4) + CheckIlu<complexd>("complexd", 1e-12);
   nfail += CheckPartialIlut<float>("float", 1e-3) + CheckPartialIlut<double>("double", 1e-11);
   nfail += CheckPartialIlut<complexs>("complexs", 1e-3) + CheckPartialIlut<complexd>("complexd", 1e-11);
   if(nfail == 0)
   {
      std::printf("Duplicate entries check passed\n");
   }
   PargemslrFinalize();
   return nfail == 0 ? 0 : 1;
}
