/* The column matching against all permutations of small matrices, and the parallel GeMSLR with both matching options. */
#include "pargemslr.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace pargemslr;

typedef std::vector<int> ivec;

static double Mag(double v) { return std::fabs(v); }
static double Mag(float v) { return std::fabs((double)v); }
template <typename R> static double Mag(const ComplexValueClass<R> &v) { return std::hypot((double)v.Real(), (double)v.Imag()); }

static void SetPhase(double &v, double m, double c, double) { v = c < 0.0 ? -m : m; }
static void SetPhase(float &v, double m, double c, double) { v = (float)(c < 0.0 ? -m : m); }
template <typename R> static void SetPhase(ComplexValueClass<R> &v, double m, double c, double s) { v = ComplexValueClass<R>((R)(m*c), (R)(m*s)); }

/* the largest number of matched rows, and the largest sum of log2|a| among those, by trying every permutation */
static void BruteForce(int n, const std::vector<double> &dense, int &card, double &best)
{
   ivec p(n);
   for(int i = 0 ; i < n ; i ++)
   {
      p[i] = i;
   }
   card = -1;
   do
   {
      int c = 0;
      double s = 0.0;
      for(int i = 0 ; i < n ; i ++)
      {
         double a = dense[i*n+p[i]];
         if(a > 0.0 && std::isfinite(a))
         {
            c ++;
            s += std::log2(a);
         }
      }
      if(c > card || (c == card && s > best))
      {
         card = c;
         best = s;
      }
   }while(std::next_permutation(p.begin(), p.end()));
}

template <typename T>
static int CheckSmall(int ntests)
{
   std::mt19937 gen(7);
   std::uniform_real_distribution<double> uni(0.0, 1.0);
   int bad = 0;
   for(int t = 0 ; t < ntests ; t ++)
   {
      int n = t % 7, kind = t % 5;
      double density = 0.15 + 0.85*uni(gen);
      ivec ia(1, 0), ja, q, r, c;
      std::vector<T> a;
      std::vector<double> dense(n*n, 0.0);
      for(int i = 0 ; i < n ; i ++)
      {
         for(int j = n-1 ; j >= 0 ; j --)
         {
            if(uni(gen) > density)
            {
               continue;
            }
            double m = kind == 0 ? 1.0 : kind == 1 ? std::pow(10.0, 60.0*uni(gen)-30.0) : kind == 2 ? std::floor(3.0*uni(gen)) : uni(gen);
            double angle = 6.28*uni(gen);
            T v;
            SetPhase(v, m, std::cos(angle), std::sin(angle));
            if(kind == 4 && uni(gen) < 0.1)
            {
               v = T(1.0)/T(0.0);
            }
            ja.push_back(j);
            a.push_back(v);
            dense[i*n+j] = Mag(v);
         }
         ia.push_back((int)ja.size());
      }

      int m = MaxProductMatchingHost(n, ia.data(), ja.data(), a.data(), q, &r, &c), card = 0;
      double best = 0.0, sum = 0.0;
      BruteForce(n, dense, card, best);

      ivec sorted(q);
      std::sort(sorted.begin(), sorted.end());
      bool ok = m == card && (int)q.size() == n;
      int found = 0;
      for(int i = 0 ; i < n && ok ; i ++)
      {
         ok = sorted[i] == i;
         double d = dense[i*n+q[i]];
         if(d > 0.0 && std::isfinite(d))
         {
            found ++;
            sum += std::log2(d);
         }
         for(int j = 0 ; j < n ; j ++)
         {
            double e = dense[i*n+j];
            ok = ok && !(e > 0.0 && std::isfinite(e) && std::ldexp(e, r[i]+c[j]) > 2.0*(1.0+1e-10));
         }
         ok = ok && (m < n || std::ldexp(d, r[i]+c[q[i]]) >= 0.5*(1.0-1e-10));
      }
      ok = ok && found >= m && (m < n || std::fabs(sum-best) <= 1e-9*(1.0+std::fabs(best)));
      if(!ok)
      {
         printf("small matrix %d (n %d): matched %d of %d, log2 product %.12g, best %.12g\n", t, n, m, card, sum, best);
         bad ++;
      }
   }
   return bad;
}

/* a grid operator with its rows reversed within groups, and optionally with rows and columns scaled: no nonzero diagonal */
template <typename T>
static void BuildMatrix(ParallelCsrMatrixClass<T> &A, int nx, int group, double decades, parallel_log &parlog)
{
   int np, myid;
   MPI_Comm comm;
   parlog.GetMpiInfo(np, myid, comm);
   int n = nx*nx, start = (int)((long int)n*myid/np), end = (int)((long int)n*(myid+1)/np);
   A.Setup(end-start, start, n, end-start, start, n, parlog);
   CooMatrixClass<T> diag, offd;
   ivec map;
   diag.Setup(end-start, end-start, 5*(end-start)+1);
   offd.Setup(end-start, n, 5*(end-start)+1);
   for(int i = start ; i < end ; i ++)
   {
      /* row i of the matrix is row g of the grid operator */
      int first = i/group*group, last = std::min(first+group, n)-1, g = first+last-i;
      int x = g%nx, y = g/nx;
      int cols[5] = {g, g-1, g+1, g-nx, g+nx};
      bool in[5] = {true, x > 0, x < nx-1, y > 0, y < nx-1};
      for(int k = 0 ; k < 5 ; k ++)
      {
         if(!in[k])
         {
            continue;
         }
         double e = decades*(std::sin(0.7*i)+std::cos(1.3*cols[k]));
         T v = T((k == 0 ? 4.2 : k == 1 ? -1.2 : -1.0)*std::pow(10.0, e));
         int j = cols[k];
         if(j >= start && j < end)
         {
            diag.PushBack(i-start, j-start, v);
         }
         else
         {
            size_t p = std::find(map.begin(), map.end(), j)-map.begin();
            if(p == map.size())
            {
               map.push_back(j);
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
static int CheckSolve(ParallelCsrMatrixClass<T> &A, int precond_option, int matching, double tol, int &its, double &res)
{
   typedef ParallelCsrMatrixClass<T> MatrixType;
   typedef ParallelVectorClass<T> VectorType;
   VectorType x, b, r;
   T one = 1.0, zero = 0.0, mone = -1.0;
   int n = A.GetNumRowsLocal();
   x.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
   b.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
   r.Setup(n, A.GetRowStartGlobal(), A.GetNumRowsGlobal(), true, A);
   b.Fill(one);

   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   ParallelGemslrClass<MatrixType, VectorType, T> precond;
   precond.SetMatrix(A);
   precond.SetWithParameterArray(params);
   precond.SetPrintOption(0);
   precond.SetGlobalPrecondOption(precond_option);
   precond.SetNumLevels(2);
   precond.SetNumSubdomains(4);
   precond.SetIluDropTolB(1e-3);
#ifndef PARGEMSLR_DEBUG
   /* the debug build stops here */
   if(precond.SetMatchingOption(7) == PARGEMSLR_SUCCESS)
   {
      return 1;
   }
#endif
   if(precond.SetMatchingOption(matching) != PARGEMSLR_SUCCESS)
   {
      return 1;
   }
   FlexGmresClass<MatrixType, VectorType, T> solver;
   solver.SetMatrix(A);
   solver.SetWithParameterArray(params);
   solver.SetPreconditioner(precond);
   solver.SetMaxNumberIterations(100);
   solver.SetTolerance(tol);
   solver.SetPrintOption(0);
   int err = solver.Setup(x, b);
   if(err == PARGEMSLR_SUCCESS)
   {
      solver.Solve(x, b);
   }
   its = solver.GetNumberIterations();
   typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type nr, nb;
   A.MatVec('N', mone, x, zero, r);
   r.Axpy(one, b);
   r.Norm2(nr);
   b.Norm2(nb);
   res = nr/nb;

   /* the preconditioner still points to the matrix of the user */
   if(precond.GetMatrix() != &A)
   {
      err = 1;
   }
   return err;
}

template <typename T>
static int CheckParallel(const char *type, double tol, double decades, parallel_log &parlog)
{
   int np, myid, bad = 0;
   MPI_Comm comm;
   parlog.GetMpiInfo(np, myid, comm);
   int options[] = {kGemslrGlobalPrecondBJ, kGemslrGlobalPrecondGeMSLR, kGemslrGlobalPrecondESMSLR};
   /* groups of 2 rows stay on one process, the reversal of all rows moves every column to another one */
   int groups[] = {2, 24*24};
   for(int group : groups)
   {
      ParallelCsrMatrixClass<T> A;
      BuildMatrix(A, 24, group, decades, parlog);
      for(int option : options)
      {
         for(int matching = kMatchingPermute ; matching <= kMatchingScale ; matching ++)
         {
            if(decades > 0.0 && matching != kMatchingScale)
            {
               continue;
            }
            int its = -1;
            double res = -1.0;
            int err = CheckSolve(A, option, matching, tol, its, res), all;
            bool ok = err == PARGEMSLR_SUCCESS && res <= 20.0*tol;
            int fail = !ok;
            MPI_Allreduce(&fail, &all, 1, MPI_INT, MPI_MAX, comm);
            bad += all;
            if(myid == 0)
            {
               printf("%s group %d decades %g precond %d matching %d: its %d res %.2e%s\n", type, group, decades, option, matching, its, res, all ? " FAILED" : "");
            }
         }
      }
   }
   return bad;
}

int main(int argc, char *argv[])
{
   PargemslrInit(&argc, &argv);
   int np, myid, bad = 0;
   MPI_Comm comm;
   parallel_log parlog;
   parlog.GetMpiInfo(np, myid, comm);

   if(myid == 0)
   {
      bad += CheckSmall<double>(3000);
      bad += CheckSmall<float>(1000);
      bad += CheckSmall<complexd>(1000);
      bad += CheckSmall<complexs>(1000);
   }
#ifndef PARGEMSLR_CUDA
   /* CUDA builds do not use the matching */
   bad += CheckParallel<double>("double", 1e-10, 0.0, parlog);
   bad += CheckParallel<double>("double", 1e-08, 2.0, parlog);
   bad += CheckParallel<float>("float", 1e-04, 0.0, parlog);
   bad += CheckParallel<complexd>("complexd", 1e-10, 0.0, parlog);
   bad += CheckParallel<complexs>("complexs", 1e-04, 0.0, parlog);
#endif

   int all;
   MPI_Allreduce(&bad, &all, 1, MPI_INT, MPI_MAX, comm);
   if(myid == 0)
   {
      printf("%s\n", all ? "column matching check FAILED" : "column matching check passed");
   }
   PargemslrFinalize();
   return all ? 1 : 0;
}
