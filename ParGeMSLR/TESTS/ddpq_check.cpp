/* The ddPQ ordering, the ILUT with it on random and degenerate matrices, and the parallel preconditioners with it. */
#include "pargemslr.hpp"
#include "../SRC/utils/ddpq.hpp"
#include "../SRC/preconditioners/ilu_ddpq.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace pargemslr;

typedef std::vector<int> ivec;

static bool IsPermutation(int n, const ivec &p)
{
   std::vector<int> count(n, 0);
   for(int i : p)
   {
      if(i < 0 || i >= n || count[i]++ > 0)
      {
         return false;
      }
   }
   return (int)p.size() == n;
}

static int Report(bool ok, const char *what, const char *type = "")
{
   if(!ok)
   {
      printf("FAILED: %s %s\n", what, type);
   }
   return ok ? 0 : 1;
}

/* CSR matrix from a dense one, zeros are not stored */
template <typename T>
static void FromDense(int n, const std::vector<T> &dense, ivec &A_i, ivec &A_j, std::vector<T> &A_a)
{
   A_i.assign(1, 0);
   A_j.clear();
   A_a.clear();
   for(int i = 0 ; i < n ; i ++)
   {
      for(int j = 0 ; j < n ; j ++)
      {
         if(PargemslrAbs(dense[i*n+j]) != 0.0)
         {
            A_j.push_back(j);
            A_a.push_back(dense[i*n+j]);
         }
      }
      A_i.push_back((int)A_j.size());
   }
}

static int CheckOrder()
{
   int bad = 0;
   ivec A_i, A_j, P, Q;
   std::vector<double> A_a;

   /* results of SchurILU's ddpq */
   FromDense<double>(3, {1, 3, 5, 4, 6, 3, 5, 6, 7}, A_i, A_j, A_a);
   int nB = DdpqOrder(3, A_i.data(), A_j.data(), A_a.data(), 0.1, P, Q);
   bad += Report(nB == 2 && P == ivec({0, 1, 2}) && Q == ivec({2, 1, 0}), "ddPQ of a 3 by 3 matrix");
   FromDense<double>(6, {0, 9, 1, 0, 0, 0, 0, 0, 0, 4, 1, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 3, 1, 0, 0, 0, 8, 0}, A_i, A_j, A_a);
   nB = DdpqOrder(6, A_i.data(), A_j.data(), A_a.data(), 0.1, P, Q);
   bad += Report(nB == 4 && P == ivec({0, 2, 3, 4, 5, 1}) && Q == ivec({3, 0, 4, 2, 1, 5}), "ddPQ of a 6 by 6 matrix");

   std::mt19937 gen(3);
   std::uniform_real_distribution<double> uni(0.0, 1.0);
   const double tols[] = {0.0, 0.1, 0.5, 1.0};
   for(int t = 0 ; t < 4000 ; t ++)
   {
      const int n = t % 41, kind = t % 5;
      const double density = uni(gen);
      std::vector<double> dense(n*n, 0.0);
      for(double &a : dense)
      {
         if(uni(gen) < density)
         {
            a = kind == 0 ? 1.0 : kind == 1 ? (double)(1+gen()%3) : kind == 2 ? std::pow(10.0, 18.0*uni(gen)-9.0) : uni(gen);
         }
      }
      FromDense(n, dense, A_i, A_j, A_a);
      nB = DdpqOrder(n, A_i.data(), A_j.data(), A_a.data(), tols[t%4], P, Q);
      bool ok = nB >= 0 && nB <= n && IsPermutation(n, P) && IsPermutation(n, Q) && (nB > 0 || A_j.empty());
      for(int i = 0 ; i < n && ok ; i ++)
      {
         if(P[i] >= nB)
         {
            continue;
         }
         /* the pivot is the largest entry of its row, and at least the sum of the others in the leading block */
         double pivot = 0.0, sum = 0.0, amax = 0.0;
         for(int k = A_i[i] ; k < A_i[i+1] ; k ++)
         {
            amax = std::max(amax, A_a[k]);
            if(Q[A_j[k]] == P[i])
            {
               pivot = A_a[k];
            }
            else if(Q[A_j[k]] < nB)
            {
               sum += A_a[k];
            }
         }
         ok = pivot > 0.0 && pivot == amax && sum <= pivot*(1.0+1e-12);
      }
      if(!ok)
      {
         printf("ddPQ wrong: test %d, n %d, nB %d\n", t, n, nB);
         bad ++;
      }
   }
   return bad;
}

/* random matrices with many zeros on the diagonal; complete factors are exact, others are only valid */
template <typename T>
static int CheckFactors(const char *type, double tol)
{
   typedef CsrMatrixClass<T> Matrix;
   typedef SequentialVectorClass<T> Vector;
   std::mt19937 gen(5);
   std::uniform_real_distribution<double> uni(-1.0, 1.0);
   const int sizes[] = {1, 2, 3, 20, 60, 61, 150, 300};
   int bad = 0;
   for(int t = 0 ; t < 64 ; t ++)
   {
      const int n = sizes[t%8];
      std::vector<T> dense(n*n, T(0.0));
      ivec perm(n);
      for(int i = 0 ; i < n ; i ++)
      {
         perm[i] = i;
      }
      std::shuffle(perm.begin(), perm.end(), gen);
      for(int i = 0 ; i < n ; i ++)
      {
         for(int k = 0 ; k < 4 ; k ++)
         {
            dense[i*n+gen()%n] = T(uni(gen));
         }
         dense[i*n+perm[i]] = T(t % 2 ? 3.0 : 1.0+uni(gen)*0.5) * T(std::pow(10.0, (double)(i % 3)));
      }

      ivec A_i, A_j, p, q, L_i, L_j, U_i, U_j;
      std::vector<T> A_a, L_a, D, U_a;
      IluDdpqStats stats;
      FromDense(n, dense, A_i, A_j, A_a);
      Matrix A;
      A.Setup(n, n, A_i[n]);
      std::copy(A_i.begin(), A_i.end(), A.GetI());
      std::copy(A_j.begin(), A_j.end(), A.GetJ());
      std::copy(A_a.begin(), A_a.end(), A.GetData());

      for(int limited = 0 ; limited < 2 ; limited ++)
      {
         const int lfil = limited ? 3 : n;
         int err = IluDdpqFactorHost(n, A_i.data(), A_j.data(), A_a.data(), limited ? 1e-2 : 0.0, lfil, T(0.0), p, q, L_i, L_j, L_a, D, U_i, U_j, U_a, stats);
         bool ok = err == PARGEMSLR_SUCCESS && IsPermutation(n, p) && IsPermutation(n, q) && (int)L_i.size() == n+1 && (int)U_i.size() == n+1 && (int)D.size() == n;
         int  total = 0;
         for(int size : stats._level_sizes)
         {
            total += size;
         }
         ok = ok && total == n;
         for(int i = 0 ; i < n && ok ; i ++)
         {
            ok = L_i[i+1]-L_i[i] <= lfil && U_i[i+1]-U_i[i] <= lfil && std::isfinite((double)PargemslrAbs(D[i]));
            for(int k = L_i[i] ; k < L_i[i+1] ; k ++)
            {
               ok = ok && L_j[k] >= 0 && L_j[k] < i;
            }
            for(int k = U_i[i] ; k < U_i[i+1] ; k ++)
            {
               ok = ok && U_j[k] > i && U_j[k] < n;
            }
         }
         bad += Report(ok, "layout of the factors", type);
      }

      /* the solve */
      Vector x, b, xt, x2;
      x.Setup(n, true);
      b.Setup(n, true);
      xt.Setup(n, true);
      x2.Setup(n, true);
      for(int i = 0 ; i < n ; i ++)
      {
         xt[i] = T(1.0+i%3);
      }
      A.MatVec('N', T(1.0), xt, T(0.0), b);
      IluClass<Matrix, Vector, T> ilu;
      ilu.SetMatrix(A);
      ilu.SetOption(kIluOptionILUT);
      ilu.SetPermutationOption(kIluReorderingDdpq);
      ilu.SetDropTolerance(0.0);
      ilu.SetMaxNnzPerRow(n);
      int err = ilu.Setup(x, b);
      err = err ? err : ilu.Solve(x, b);
      double diff = 0.0;
      for(int i = 0 ; i < n ; i ++)
      {
         double d = PargemslrAbs(x[i]-xt[i]);
         diff = d <= diff ? diff : d;
      }
      if(err != PARGEMSLR_SUCCESS || !(diff <= tol))
      {
         printf("FAILED: exact solve %s n %d test %d: error %d, difference %e\n", type, n, t, err, diff);
         bad ++;
      }
   }
   return bad;
}

/* matrices without a nonsingular choice of pivots: finite factors, no crash */
template <typename T>
static int CheckDegenerate(const char *type)
{
   int bad = 0;
   for(int n : {0, 1, 2, 7, 130})
   {
      for(int kind = 0 ; kind < 7 ; kind ++)
      {
         std::vector<T> dense(n*n, T(0.0));
         for(int i = 0 ; i < n ; i ++)
         {
            for(int j = 0 ; j < n ; j ++)
            {
               bool in = kind == 1 ? i % 3 != 0 && (i+j) % 5 == 0 :      /* empty rows */
                         kind == 2 ? j % 3 != 0 && (i+j) % 5 == 0 :      /* empty columns */
                         kind == 3 ? j == 0 || i == 0 :                  /* structurally singular for n > 2 */
                         kind == 4 ? true :                              /* rank 1, all entries the same */
                         kind == 5 ? j == n-1-i :                        /* a permutation */
                         kind == 6 ? i == j : false;                     /* diagonal; 0: the zero matrix */
               dense[i*n+j] = T(in ? 2.0 : 0.0);
            }
         }
         ivec A_i, A_j, p, q, L_i, L_j, U_i, U_j;
         std::vector<T> A_a, L_a, D, U_a;
         IluDdpqStats stats;
         FromDense(n, dense, A_i, A_j, A_a);
         int  err = IluDdpqFactorHost(n, A_i.data(), A_j.data(), A_a.data(), 0.0, n, T(0.0), p, q, L_i, L_j, L_a, D, U_i, U_j, U_a, stats);
         bool ok = err == PARGEMSLR_SUCCESS && IsPermutation(n, p) && IsPermutation(n, q);
         for(const std::vector<T> *v : {&L_a, &D, &U_a})
         {
            for(const T &a : *v)
            {
               ok = ok && std::isfinite((double)PargemslrAbs(a));
            }
         }
         int empty = kind == 0 ? n : kind == 1 ? (n+2)/3 : 0;
         ok = ok && (kind == 1 ? stats._zero_rows >= empty : stats._zero_rows == empty || kind == 2);
         ok = ok && (kind < 5 || (stats._small_pivots == 0 && L_j.empty() && U_j.empty()));
         if(!ok)
         {
            printf("FAILED: degenerate %s n %d kind %d\n", type, n, kind);
            bad ++;
         }
      }
   }
   return bad;
}

/* the same factors with stored zeros, repeated entries and unsorted rows */
static int CheckStored()
{
   const int n = 90;
   ivec A_i(1, 0), A_j, B_i(1, 0), B_j, p[2], q[2], L_i[2], L_j[2], U_i[2], U_j[2];
   std::vector<double> A_a, B_a, L_a[2], D[2], U_a[2];
   IluDdpqStats stats;
   for(int i = 0 ; i < n ; i ++)
   {
      for(int k = 0 ; k < 4 ; k ++)
      {
         A_j.push_back((7*i+k*k*11+3) % n);
         A_a.push_back(k < 2 ? 4.0 : k*0.25);
      }
      for(int k = 3 ; k >= 0 ; k --)
      {
         int    j = A_j[4*i+k];
         double a = A_a[4*i+k];
         B_j.push_back(j);
         B_a.push_back(a-0.5);
         B_j.push_back((j+1+k) % n);
         B_a.push_back(0.0);
         B_j.push_back(j);
         B_a.push_back(0.5);
      }
      A_i.push_back((int)A_j.size());
      B_i.push_back((int)B_j.size());
   }
   int err = IluDdpqFactorHost(n, A_i.data(), A_j.data(), A_a.data(), 1e-3, 20, 0.0, p[0], q[0], L_i[0], L_j[0], L_a[0], D[0], U_i[0], U_j[0], U_a[0], stats);
   err += IluDdpqFactorHost(n, B_i.data(), B_j.data(), B_a.data(), 1e-3, 20, 0.0, p[1], q[1], L_i[1], L_j[1], L_a[1], D[1], U_i[1], U_j[1], U_a[1], stats);
   return Report(err == 0 && p[0] == p[1] && q[0] == q[1] && L_i[0] == L_i[1] && U_i[0] == U_i[1] && D[0] == D[1], "stored zeros, repeated entries and unsorted rows");
}

/* another order after ddPQ, and the options that ddPQ does not support */
template <typename T>
static int CheckOptions(const char *type)
{
   typedef CsrMatrixClass<T> Matrix;
   typedef SequentialVectorClass<T> Vector;
   typedef IluClass<Matrix, Vector, T> Ilu;
   int bad = 0;
   Matrix A;
   A.Laplacian(9, 9, 1, T(0.1), T(0.2), T(0.0), T(0.0));
   int n = A.GetNumRowsLocal();
   Vector x, b, x2;
   x.Setup(n, true);
   x2.Setup(n, true);
   b.Setup(n, true);
   b.Fill(T(1.0));

   Ilu fresh, ilu;
   for(Ilu *p : {&fresh, &ilu})
   {
      p->SetMatrix(A);
      p->SetOption(kIluOptionILUT);
      p->SetDropTolerance(1e-2);
   }
   fresh.SetPermutationOption(kIluReorderingRcm);
   ilu.SetPermutationOption(kIluReorderingDdpq);
   int err = fresh.Setup(x, b) + ilu.Setup(x, b);
   bad += Report(ilu.GetColPermutationVector().GetLengthLocal() == n, "ddPQ has a column order", type);
   Matrix A2(A);
   ilu.SetMatrix(A2);
   ilu.SetPermutationOption(kIluReorderingRcm);
   err += ilu.Setup(x, b) + fresh.Solve(x, b) + ilu.Solve(x2, b);
   bool same = err == 0;
   for(int i = 0 ; i < n ; i ++)
   {
      same = same && x[i] == x2[i];
   }
   bad += Report(same, "RCM after ddPQ", type);

#ifdef NDEBUG
   /* these print an error, and stop a debug build */
   for(int k = 0 ; k < 4 ; k ++)
   {
      Ilu other;
      other.SetMatrix(A);
      other.SetPermutationOption(kIluReorderingDdpq);
      other.SetOption(k == 0 ? kIluOptionILUK : k == 1 ? kIluOptionPartialILUT : kIluOptionILUT);
      other.SetSupernodalOption(k == 2 ? kIluSupernodalAlways : kIluSupernodalAuto);
      other.SetModified(k == 3);
      bad += Report(other.Setup(x, b) == PARGEMSLR_ERROR_INVALED_OPTION, "an option without ddPQ is refused", type);
   }
   if(PargemslrIsComplex<T>::value)
   {
      Ilu other;
      other.SetMatrix(A);
      other.SetPermutationOption(kIluReorderingDdpq);
      other.SetIluComplexShift(-1.0);
      bad += Report(other.Setup(x, b) == PARGEMSLR_ERROR_INVALED_OPTION, "the complex shift is refused", type);
   }
#endif
   return bad;
}

/* rows of a grid operator, with rows 2i and 2i+1 swapped so that the largest entries are off the diagonal */
template <typename T>
static void BuildMatrix(ParallelCsrMatrixClass<T> &A, int nx, parallel_log &parlog)
{
   int np, myid;
   MPI_Comm comm;
   parlog.GetMpiInfo(np, myid, comm);
   int n = nx*nx, start = n/2*myid/np*2, end = myid == np-1 ? n : n/2*(myid+1)/np*2;
   A.Setup(end-start, start, n, end-start, start, n, parlog);
   CooMatrixClass<T> diag, offd;
   ivec map;
   diag.Setup(end-start, end-start, 5*(end-start)+1);
   offd.Setup(end-start, n, 5*(end-start)+1);
   for(int i = start ; i < end ; i ++)
   {
      int g = (i ^ 1) < n ? (i ^ 1) : i, x = g%nx, y = g/nx;
      int cols[5] = {g, g-1, g+1, g-nx, g+nx};
      bool in[5] = {true, x > 0, x < nx-1, y > 0, y < nx-1};
      for(int k = 0 ; k < 5 ; k ++)
      {
         if(!in[k])
         {
            continue;
         }
         T v = T(k == 0 ? 4.2 : k == 1 ? -1.2 : -1.0);
         if(cols[k] >= start && cols[k] < end)
         {
            diag.PushBack(i-start, cols[k]-start, v);
         }
         else
         {
            size_t p = std::find(map.begin(), map.end(), cols[k])-map.begin();
            if(p == map.size())
            {
               map.push_back(cols[k]);
            }
            offd.PushBack(i-start, (int)p, v);
         }
      }
   }
   diag.SetNumNonzeros();
   offd.SetNumNonzeros();
   offd.SetNumCols((int)map.size());
   A.GetOffdMap().Setup((int)map.size());
   for(size_t k = 0 ; k < map.size() ; k ++)
   {
      A.GetOffdMap()[(int)k] = map[k];
   }
   diag.ToCsr(kMemoryHost, A.GetDiagMat());
   offd.ToCsr(kMemoryHost, A.GetOffdMat());
   A.SortOffdMap();
}

template <typename T>
static int CheckParallel(const char *type, double tol, parallel_log &parlog)
{
   typedef ParallelCsrMatrixClass<T> Matrix;
   typedef ParallelVectorClass<T> Vector;
   int np, myid, bad = 0;
   MPI_Comm comm;
   parlog.GetMpiInfo(np, myid, comm);
   struct { const char *name; int precond, B, C, nx, matching; } cases[] = {
      {"BJ",                 kGemslrGlobalPrecondBJ,     kGemslrBSolveILUT,   kGemslrCSolveBJILUT,  24, kMatchingNo},
      {"GeMSLR",             kGemslrGlobalPrecondGeMSLR, kGemslrBSolveILUT,   kGemslrCSolveBJILUT,  24, kMatchingNo},
      {"GeMSLR, matching",   kGemslrGlobalPrecondGeMSLR, kGemslrBSolveILUT,   kGemslrCSolveBJILUT,  24, kMatchingScale},
      {"GeMSLR, B GeMSLR",   kGemslrGlobalPrecondGeMSLR, kGemslrBSolveGemslr, kGemslrCSolveBJILUT2, 24, kMatchingScale},
      {"GeMSLR, C on one rank", kGemslrGlobalPrecondGeMSLR, kGemslrBSolveILUT, kGemslrCSolveILUT,   24, kMatchingNo},
      {"BJ, 1 unknown",      kGemslrGlobalPrecondBJ,     kGemslrBSolveILUT,   kGemslrCSolveBJILUT,  1,  kMatchingNo},
      {"GeMSLR, 1 unknown",  kGemslrGlobalPrecondGeMSLR, kGemslrBSolveILUT,   kGemslrCSolveBJILUT,  1,  kMatchingNo}};
   for(const auto &c : cases)
   {
#ifdef PARGEMSLR_CUDA
      /* CUDA builds do not use the matching */
      if(c.matching != kMatchingNo) continue;
#endif
      Matrix A;
      BuildMatrix(A, c.nx, parlog);
      Vector x, b, r;
      int n = A.GetNumRowsLocal();
      x.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
      b.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
      r.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
      b.Fill(T(1.0));

      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      params[PARGEMSLR_IO_ILU_PERM_OPTION_GLOBAL] = kIluReorderingDdpq;
      params[PARGEMSLR_IO_ILU_PERM_OPTION_LOCAL] = kIluReorderingDdpq;
      params[PARGEMSLR_IO_ADVANCED_MATCHING] = c.matching;
      ParallelGemslrClass<Matrix, Vector, T> precond;
      FlexGmresClass<Matrix, Vector, T> solver;
      precond.SetMatrix(A);
      precond.SetWithParameterArray(params);
      precond.SetPrintOption(0);
      precond.SetGlobalPrecondOption(c.precond);
      precond.SetPreconditionerOptionB(c.B);
      precond.SetPreconditionerOptionC(c.C);
      precond.SetNumLevels(2);
      precond.SetNumSubdomains(4);
      precond.SetIluDropTolB(1e-3);
      precond.SetIluDropTolC(1e-3);
      solver.SetMatrix(A);
      solver.SetWithParameterArray(params);
      solver.SetPreconditioner(precond);
      solver.SetMaxNumberIterations(100);
      solver.SetTolerance(tol);
      solver.SetPrintOption(0);
      int err = solver.Setup(x, b);
      err = err ? err : solver.Solve(x, b);
      typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type nr = 0.0, nb = 1.0;
      if(err == PARGEMSLR_SUCCESS)
      {
         A.MatVec('N', T(-1.0), x, T(0.0), r);
         r.Axpy(T(1.0), b);
         r.Norm2(nr);
         b.Norm2(nb);
      }
      int fail = !(err == PARGEMSLR_SUCCESS && nr <= 20.0*tol*nb), all;
      MPI_Allreduce(&fail, &all, 1, MPI_INT, MPI_MAX, comm);
      bad += all;
      if(myid == 0)
      {
         printf("%s %s: its %d res %.2e%s\n", type, c.name, solver.GetNumberIterations(), (double)(nr/nb), all ? " FAILED" : "");
      }

#ifdef NDEBUG
      if(c.precond == kGemslrGlobalPrecondBJ && np > 1 && c.nx > 1)
      {
         ParallelGemslrClass<Matrix, Vector, T> eschur;
         eschur.SetMatrix(A);
         eschur.SetWithParameterArray(params);
         eschur.SetPrintOption(-1);
         eschur.SetGlobalPrecondOption(kGemslrGlobalPrecondESMSLR);
         eschur.SetNumLevels(2);
         fail = eschur.Setup(x, b) != PARGEMSLR_ERROR_INVALED_OPTION;
         MPI_Allreduce(&fail, &all, 1, MPI_INT, MPI_MAX, comm);
         bad += Report(!all, "ESCHUR refuses ddPQ", type);
      }
#endif
   }
   return bad;
}

int main(int argc, char *argv[])
{
   PargemslrInit(&argc, &argv);
   int np, myid, bad = 0, all;
   MPI_Comm comm;
   {
      parallel_log parlog;
      parlog.GetMpiInfo(np, myid, comm);
      if(myid == 0)
      {
         bad += CheckOrder();
         bad += CheckFactors<double>("double", 1e-8) + CheckFactors<float>("float", 5e-2);
         bad += CheckFactors<complexd>("complexd", 1e-8) + CheckFactors<complexs>("complexs", 5e-2);
         bad += CheckDegenerate<double>("double") + CheckDegenerate<float>("float");
         bad += CheckDegenerate<complexd>("complexd") + CheckDegenerate<complexs>("complexs");
         bad += CheckStored();
         bad += CheckOptions<double>("double") + CheckOptions<float>("float");
         bad += CheckOptions<complexd>("complexd") + CheckOptions<complexs>("complexs");
      }
      bad += CheckParallel<double>("double", 1e-10, parlog);
      bad += CheckParallel<float>("float", 1e-4, parlog);
      bad += CheckParallel<complexd>("complexd", 1e-10, parlog);
      bad += CheckParallel<complexs>("complexs", 1e-4, parlog);
      MPI_Allreduce(&bad, &all, 1, MPI_INT, MPI_MAX, comm);
      if(myid == 0)
      {
         printf("%s\n", all ? "ddPQ check FAILED" : "ddPQ check passed");
      }
   }
   PargemslrFinalize();
   return all ? 1 : 0;
}
