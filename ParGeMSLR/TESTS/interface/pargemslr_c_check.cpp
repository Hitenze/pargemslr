/**
 * @file pargemslr_c_check.cpp
 * @brief Tests of the C interface: same result as the C++ classes, errors, options, communicators.
 */

#include "pargemslr_c.h"
#include "pargemslr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace pargemslr;

static int g_failed = 0;

static void Check(bool ok, const char *name, MPI_Comm comm)
{
   int local = ok ? 1 : 0, global, rank;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, comm);
   MPI_Comm_rank(comm, &rank);
   if(!global)
   {
      g_failed ++;
      if(rank == 0)
      {
         fprintf(stderr, "FAILED: %s\n", name);
      }
   }
}

template <typename T> struct ScalarInfo;
template <> struct ScalarInfo<float>    { static const PargemslrScalarType type = PARGEMSLR_C_FLOAT; };
template <> struct ScalarInfo<double>   { static const PargemslrScalarType type = PARGEMSLR_C_DOUBLE; };
template <> struct ScalarInfo<complexs> { static const PargemslrScalarType type = PARGEMSLR_C_COMPLEX_FLOAT; };
template <> struct ScalarInfo<complexd> { static const PargemslrScalarType type = PARGEMSLR_C_COMPLEX_DOUBLE; };

static void SetValue(complexs &a, double re, double im) { a = complexs((float)re, (float)im); }
static void SetValue(complexd &a, double re, double im) { a = complexd(re, im); }

#include "test_matrix.hpp"

/* reverse the entries of each row, and the order of the off-diagonal columns */
template <typename T>
static TestMatrix<T> Reversed(const TestMatrix<T> &A)
{
   TestMatrix<T> B = A;
   for(int r = 0 ; r < A.nloc ; r ++)
   {
      std::reverse(B.dj.begin() + B.di[r], B.dj.begin() + B.di[r+1]);
      std::reverse(B.da.begin() + B.di[r], B.da.begin() + B.di[r+1]);
      std::reverse(B.oj.begin() + B.oi[r], B.oj.begin() + B.oi[r+1]);
      std::reverse(B.oa.begin() + B.oi[r], B.oa.begin() + B.oi[r+1]);
   }
   std::reverse(B.map.begin(), B.map.end());
   for(size_t k = 0 ; k < B.oj.size() ; k ++)
   {
      B.oj[k] = (int)B.map.size() - 1 - B.oj[k];
   }
   return B;
}

/* column j becomes column j+1, the last one the first: no large entry stays on the diagonal */
template <typename T>
static TestMatrix<T> ShiftedColumns(const TestMatrix<T> &A)
{
   TestMatrix<T> B;
   B.comm = A.comm;
   B.n = A.n;
   B.start = A.start;
   B.nloc = A.nloc;
   std::vector<long int> cols;
   std::vector<T>        vals;
   std::vector<int>      ptr(1, 0);
   for(int r = 0 ; r < A.nloc ; r ++)
   {
      for(int k = A.di[r] ; k < A.di[r+1] ; k ++) { cols.push_back((A.start + A.dj[k] + 1) % A.n); vals.push_back(A.da[k]); }
      for(int k = A.oi[r] ; k < A.oi[r+1] ; k ++) { cols.push_back((A.map[A.oj[k]] + 1) % A.n); vals.push_back(A.oa[k]); }
      ptr.push_back((int)cols.size());
   }
   const long int end = A.start + A.nloc;
   for(size_t k = 0 ; k < cols.size() ; k ++)
   {
      if(cols[k] < A.start || cols[k] >= end) { B.map.push_back(cols[k]); }
   }
   std::sort(B.map.begin(), B.map.end());
   B.map.erase(std::unique(B.map.begin(), B.map.end()), B.map.end());
   B.di.push_back(0);
   B.oi.push_back(0);
   for(int r = 0 ; r < A.nloc ; r ++)
   {
      for(int k = ptr[r] ; k < ptr[r+1] ; k ++)
      {
         if(cols[k] >= A.start && cols[k] < end)
         {
            B.dj.push_back((int)(cols[k] - A.start));
            B.da.push_back(vals[k]);
         }
         else
         {
            B.oj.push_back((int)(std::lower_bound(B.map.begin(), B.map.end(), cols[k]) - B.map.begin()));
            B.oa.push_back(vals[k]);
         }
      }
      B.di.push_back((int)B.dj.size());
      B.oi.push_back((int)B.oj.size());
   }
   return B;
}

template <typename T>
static bool Same(const std::vector<T> &a, const std::vector<T> &b)
{
   return a.size() == b.size() && (a.empty() || !memcmp(a.data(), b.data(), a.size()*sizeof(T)));
}

typedef const char* Setting[2];

static const Setting kBj[]      = {{"global_precond", "BJ"}, {"ilu_droptol", "1e-3"}, {NULL, NULL}};
static const Setting kBjIluk[]  = {{"global_precond", "BJ"}, {"b_precond_top", "ILUK"}, {"ilu_lfil", "1"}, {NULL, NULL}};
static const Setting kGemslr[]  = {{"global_precond", "GEMSLR"}, {"use_global_partition", "1"}, {"nlev_global", "3"},
                                   {"ncomp_global", "8"}, {"lr_rank1", "8"}, {"lr_rank2", "8"}, {"c_precond", "BJILUT"}, {NULL, NULL}};
static const Setting kGemslrLocal[] = {{"global_precond", "GEMSLR"}, {"use_global_partition", "0"}, {"nlev_global", "3"},
                                   {"ncomp_global", "4"}, {"lr_rank1", "8"}, {"lr_rank2", "4"}, {"inner_iteration", "0"}, {NULL, NULL}};
static const Setting kEschur[]  = {{"global_precond", "ESCHUR"}, {"use_global_partition", "0"}, {"nlev_global", "3"},
                                   {"ncomp_global", "4"}, {"lr_rank1", "8"}, {"lr_rank2", "4"}, {NULL, NULL}};
static const Setting kNdSupernodal[] = {{"global_precond", "GEMSLR"}, {"use_global_partition", "1"}, {"global_partition_option", "ND"},
                                   {"nlev_global", "3"}, {"ncomp_global", "4"}, {"lr_rank1", "8"}, {"lr_rank2", "4"},
                                   {"ilu_droptol", "1e-6"}, {"ilu_supernodal", "ALWAYS"}, {"gs_option", "1"}, {NULL, NULL}};

static const Setting kGemslrBlock[] = {{"global_precond", "GEMSLR"}, {"use_global_partition", "1"}, {"nlev_global", "3"},
                                   {"ncomp_global", "8"}, {"lr_rank1", "8"}, {"lr_rank2", "8"}, {"lr_block_size", "4"}, {NULL, NULL}};

static const Setting kBjMatching[] = {{"global_precond", "BJ"}, {"ilu_droptol", "1e-3"}, {"matching", "1"}, {NULL, NULL}};
static const Setting kGemslrMatching[] = {{"global_precond", "GEMSLR"}, {"use_global_partition", "1"}, {"nlev_global", "3"},
                                   {"ncomp_global", "8"}, {"lr_rank1", "8"}, {"lr_rank2", "8"}, {"matching", "2"}, {NULL, NULL}};
static const Setting kBjDdpq[]  = {{"global_precond", "BJ"}, {"ilu_droptol", "1e-3"}, {"ilu_perm_option", "DDPQ"}, {NULL, NULL}};

/* the C++ classes, called like in the parallel drivers */
template <typename T>
static std::vector<T> NativeApply(const TestMatrix<T> &A, const Setting *settings, const std::vector<T> &b_in)
{
   double params[PARGEMSLR_IO_SIZE];
   PargemslrSetDefaultParameterArray(params);
   params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = 0;
   for( ; (*settings)[0] ; settings ++)
   {
      std::string name = (*settings)[0], value = (*settings)[1];
      double number = atof(value.c_str());
#define BOTH(slot) params[slot##_GLOBAL] = params[slot##_LOCAL] = number
      if(name == "global_precond")
         params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = value == "BJ" ? kGemslrGlobalPrecondBJ :
            value == "ESCHUR" ? kGemslrGlobalPrecondESMSLR : kGemslrGlobalPrecondGeMSLR;
      else if(name == "use_global_partition") params[PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION] = number;
      else if(name == "b_precond_top")  params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND1] = kGemslrBSolveILUK;
      else if(name == "c_precond")      params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = kGemslrCSolveBJILUT;
      else if(name == "global_partition_option") params[PARGEMSLR_IO_PREPOSS_PARTITION_GLOBAL] = kGemslrPartitionND;
      else if(name == "nlev_global")    params[PARGEMSLR_IO_PREPOSS_NLEV_GLOBAL] = number;
      else if(name == "ncomp_global")   params[PARGEMSLR_IO_PREPOSS_NCOMP_GLOBAL] = number;
      else if(name == "inner_iteration") params[PARGEMSLR_IO_SCHUR_ENABLE] = number;
      else if(name == "gs_option")      params[PARGEMSLR_IO_ADVANCED_GRAM_SCHMIDT] = number;
      else if(name == "lr_rank1")       { BOTH(PARGEMSLR_IO_LR_RANK1); }
      else if(name == "lr_rank2")       { BOTH(PARGEMSLR_IO_LR_RANK2); }
      else if(name == "lr_block_size")  params[PARGEMSLR_IO_LR_BLOCK_SIZE] = number;
      else if(name == "matching")       params[PARGEMSLR_IO_ADVANCED_MATCHING] = number;
      else if(name == "ilu_lfil")       { BOTH(PARGEMSLR_IO_ILU_LFIL_B); BOTH(PARGEMSLR_IO_ILU_LFIL_C); }
      else if(name == "ilu_droptol")
      {
         BOTH(PARGEMSLR_IO_ILU_DROPTOL_B); BOTH(PARGEMSLR_IO_ILU_DROPTOL_EF);
         BOTH(PARGEMSLR_IO_ILU_DROPTOL_S); BOTH(PARGEMSLR_IO_ILU_DROPTOL_C);
      }
      else if(name == "ilu_perm_option")
      {
         number = kIluReorderingDdpq;
         BOTH(PARGEMSLR_IO_ILU_PERM_OPTION);
      }
      else if(name == "ilu_supernodal")
      {
         number = kIluSupernodalAlways;
         BOTH(PARGEMSLR_IO_ILU_SUPERNODAL_OPTION);
      }
      else
      {
         fprintf(stderr, "unknown setting %s\n", name.c_str());
         MPI_Abort(MPI_COMM_WORLD, 1);
      }
#undef BOTH
   }

   parallel_log parlog(A.comm);
   ParallelCsrMatrixClass<T> mat;
   mat.Setup(A.nloc, A.start, A.n, A.nloc, A.start, A.n, parlog);
   mat.GetDiagMat().Setup(A.nloc, A.nloc, (int)A.dj.size());
   mat.GetOffdMat().Setup(A.nloc, (int)A.map.size(), (int)A.oj.size());
   mat.GetOffdMap().Setup((int)A.map.size());
   std::copy(A.di.begin(), A.di.end(), mat.GetDiagMat().GetI());
   std::copy(A.dj.begin(), A.dj.end(), mat.GetDiagMat().GetJ());
   std::copy(A.da.begin(), A.da.end(), mat.GetDiagMat().GetData());
   std::copy(A.oi.begin(), A.oi.end(), mat.GetOffdMat().GetI());
   std::copy(A.oj.begin(), A.oj.end(), mat.GetOffdMat().GetJ());
   std::copy(A.oa.begin(), A.oa.end(), mat.GetOffdMat().GetData());
   std::copy(A.map.begin(), A.map.end(), mat.GetOffdMap().GetData());
   mat.SetupMatvec();

   ParallelVectorClass<T> x, b;
   x.Setup(A.nloc, true, parlog);
   b.Setup(A.nloc, true, parlog);
   std::copy(b_in.begin(), b_in.end(), b.GetData());

   ParallelGemslrClass<ParallelCsrMatrixClass<T>, ParallelVectorClass<T>, T> precond;
   pargemslr_global::_mersenne_twister_engine.seed(0);
   precond.SetWithParameterArray(params);
   precond.SetMatrix(mat);
   precond.SetSolveLocation(kMemoryHost);
   precond.Setup(x, b);
   precond.Solve(x, b);
   std::vector<T> result(x.GetData(), x.GetData() + A.nloc);
   precond.Clear();
   return result;
}

static void SetOptions(PargemslrSolver solver, const Setting *settings, MPI_Comm comm)
{
   for( ; (*settings)[0] ; settings ++)
   {
      Check(!PargemslrSolverSetOption(solver, (*settings)[0], (*settings)[1]), (*settings)[0], comm);
   }
}

template <typename T>
static void TestSameAsNative(MPI_Comm comm, const char *type)
{
   struct { const char *name; const Setting *settings; bool shifted; } cases[] = {
      {"BJ", kBj, false}, {"BJ-ILUK", kBjIluk, false}, {"GEMSLR", kGemslr, false}, {"GEMSLR-local", kGemslrLocal, false},
      {"ESCHUR", kEschur, false}, {"ND-supernodal", kNdSupernodal, false},
      {"GEMSLR-block", kGemslrBlock, false}, {"BJ-ddPQ", kBjDdpq, true},
#ifndef PARGEMSLR_CUDA
      /* CUDA builds do not use the matching */
      {"BJ-matching", kBjMatching, true}, {"GEMSLR-matching", kGemslrMatching, true},
#endif
   };

   const TestMatrix<T> A0 = Convection<T>(comm, 12, 11, 10, 0.2, false);
   const TestMatrix<T> C0 = Convection<T>(comm, 7, 8, 9, -0.3, false);
   std::vector<T> b = TestVector(A0);

   for(size_t k = 0 ; k < sizeof(cases)/sizeof(cases[0]) ; k ++)
   {
      TestMatrix<T> A = cases[k].shifted ? ShiftedColumns(A0) : A0;
      TestMatrix<T> C = cases[k].shifted ? ShiftedColumns(C0) : C0;
      TestMatrix<T> R = Reversed(A);
      std::string name = std::string(type) + " " + cases[k].name;
      std::vector<T> native = NativeApply(A, cases[k].settings, b);

      PargemslrSolver solver;
      Check(!PargemslrSolverCreate(ScalarInfo<T>::type, &solver), "create", comm);
      SetOptions(solver, cases[k].settings, comm);

      std::vector<T> b2 = b, x(A.nloc), y(A.nloc);
      PargemslrMatrix view = A.View();
      int err = PargemslrSolverSetup(solver, &view);
      Check(!err, (name + ": setup").c_str(), comm);
      if(err)
      {
         fprintf(stderr, "%s\n", PargemslrSolverGetErrorMessage(solver));
      }
      Check(!PargemslrSolverApply(solver, b2.data(), x.data(), PARGEMSLR_C_HOST), (name + ": apply").c_str(), comm);
      Check(Same(x, native), (name + ": same as native").c_str(), comm);
      Check(Same(b2, b), (name + ": b is not changed").c_str(), comm);
      PargemslrSolverApply(solver, b2.data(), y.data(), PARGEMSLR_C_HOST);
      Check(Same(x, y), (name + ": second apply").c_str(), comm);
      y = b;
      PargemslrSolverApply(solver, y.data(), y.data(), PARGEMSLR_C_HOST);
      Check(Same(x, y), (name + ": in place").c_str(), comm);

      PargemslrInfo info;
      long int nnz = (long int)(A.da.size() + A.oa.size()), nnz_global;
      MPI_Allreduce(&nnz, &nnz_global, 1, MPI_LONG, MPI_SUM, comm);
      Check(!PargemslrSolverGetInfo(solver, &info) && info.nnz_matrix == nnz_global && info.nnz_ilu > 0,
            (name + ": info").c_str(), comm);

      /* other matrix, then the same matrix with other column orders */
      view = C.View();
      Check(!PargemslrSolverSetup(solver, &view), (name + ": new matrix").c_str(), comm);
      std::vector<T> xc(C.nloc), bc = TestVector(C);
      Check(!PargemslrSolverApply(solver, bc.data(), xc.data(), PARGEMSLR_C_HOST), (name + ": new matrix").c_str(), comm);
      Check(Same(xc, NativeApply(C, cases[k].settings, bc)), (name + ": new matrix same as native").c_str(), comm);
      view = R.View();
      Check(!PargemslrSolverSetup(solver, &view), (name + ": column order").c_str(), comm);
      PargemslrSolverApply(solver, b.data(), y.data(), PARGEMSLR_C_HOST);
      Check(Same(x, y), (name + ": column order").c_str(), comm);

      PargemslrSolverDestroy(&solver);
      Check(solver == NULL, "destroy", comm);
   }
}

static int SetupCode(const TestMatrix<double> &A, PargemslrSolver solver)
{
   PargemslrMatrix view = A.View();
   return PargemslrSolverSetup(solver, &view);
}

static void TestErrors(MPI_Comm comm)
{
   int np, myid;
   MPI_Comm_size(comm, &np);
   MPI_Comm_rank(comm, &myid);
   const bool last = myid == np-1;

   PargemslrSolver solver;
   Check(PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, NULL) == PARGEMSLR_C_ERR_ARGUMENT, "create without output", comm);
   Check(PargemslrSolverCreate((PargemslrScalarType)9, &solver) == PARGEMSLR_C_ERR_ARGUMENT && !solver, "unknown type", comm);
   Check(!PargemslrSolverDestroy(&solver), "destroy of NULL", comm);
   Check(!PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver), "create", comm);

   TestMatrix<double> good = Convection<double>(comm, 6, 6, 6, 0.1, false);
   std::vector<double> b = TestVector(good), x(good.nloc);
   Check(PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST) == PARGEMSLR_C_ERR_ORDER, "apply before setup", comm);
   Check(PargemslrSolverSetup(solver, NULL) == PARGEMSLR_C_ERR_ARGUMENT, "setup without matrix", comm);

   /* the error is on the last rank only, all ranks must return it */
   TestMatrix<double> A = good;
   if(last) { A.dj[1] = A.dj[0]; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "duplicate entry", comm);
   A = good;
   if(last) { A.dj[0] = A.nloc; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "column out of range", comm);
   A = good;
   if(last) { A.dj[0] = -1; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "negative column", comm);
   A = good;
   if(last) { A.da[2] = NAN; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "NaN entry", comm);
   A = good;
   if(last) { A.di[1] = A.di[2] + 1; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "decreasing row pointer", comm);
   A = good;
   if(last) { A.start += 1; }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "wrong row start", comm);
   A = good;
   A.n += 1;
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "wrong global size", comm);
   if(np > 1)
   {
      A = good;
      if(last) { A.map[0] = A.start; }
      Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "local column in the off-diagonal map", comm);
      A = good;
      if(last) { A.map[1] = A.map[0]; }
      Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "duplicate column in the off-diagonal map", comm);
   }
   A = good;
   if(last)
   {
      /* empty the last row */
      A.dj.resize(A.di[A.nloc-1]);
      A.da.resize(A.di[A.nloc-1]);
      A.di[A.nloc] = A.di[A.nloc-1];
      A.oj.resize(A.oi[A.nloc-1]);
      A.oa.resize(A.oi[A.nloc-1]);
      A.oi[A.nloc] = A.oi[A.nloc-1];
   }
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_MATRIX, "empty row", comm);
   Check(strlen(PargemslrSolverGetErrorMessage(solver)) > 0, "error message", comm);
   Check(PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST) == PARGEMSLR_C_ERR_ORDER, "apply after a failed setup", comm);
   PargemslrInfo info;
   Check(PargemslrSolverGetInfo(solver, &info) == PARGEMSLR_C_ERR_ORDER, "info after a failed setup", comm);

   /* the solver still works after the errors */
   Check(!SetupCode(good, solver), "setup after errors", comm);
   Check(!PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST), "apply after errors", comm);

   /* other options on one rank are an error, the print level is the one of rank 0 */
   if(np > 1)
   {
      if(last) { PargemslrSolverSetOption(solver, "nlev_global", "3"); }
      Check(SetupCode(good, solver) == PARGEMSLR_C_ERR_OPTION, "different options on the ranks", comm);
      PargemslrSolverSetOption(solver, "nlev_global", "3");
      PargemslrSolverSetOption(solver, "print_level", myid == 0 ? "1" : "0");
      Check(!SetupCode(good, solver) && !PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST), "output of one rank", comm);
      PargemslrSolverSetOption(solver, "print_level", "0");
      Check(!SetupCode(good, solver), "setup without output", comm);
   }
   if(good.nloc > 0)
   {
      Check(PargemslrSolverApply(solver, NULL, x.data(), PARGEMSLR_C_HOST) == PARGEMSLR_C_ERR_ARGUMENT, "apply without b", comm);
   }
#ifndef PARGEMSLR_CUDA
   Check(PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_DEVICE) == PARGEMSLR_C_ERR_ARGUMENT, "wrong location", comm);
   PargemslrMatrix view = good.View();
   view.location = PARGEMSLR_C_DEVICE;
   Check(PargemslrSolverSetup(solver, &view) == PARGEMSLR_C_ERR_ARGUMENT, "device matrix in a CPU build", comm);
#endif
   PargemslrSolverDestroy(&solver);
}

/* dense 4*4 blocks with a small diagonal, the ILU without pivoting overflows */
static void TestOverflow(MPI_Comm comm)
{
   int np, myid;
   MPI_Comm_size(comm, &np);
   MPI_Comm_rank(comm, &myid);
   TestMatrix<double> A;
   const int n = 40;
   A.comm = comm;
   A.n = (long int)n*np;
   A.start = (long int)n*myid;
   A.nloc = n;
   A.di.push_back(0);
   A.oi.assign(n+1, 0);
   for(int i = 0 ; i < n ; i ++)
   {
      for(int j = i - i % 4 ; j < i - i % 4 + 4 ; j ++)
      {
         /* on the last rank only */
         A.dj.push_back(j);
         A.da.push_back(i == j ? 1.0 : (myid == np-1 ? 1e+200 : 0.1));
      }
      A.di.push_back((int)A.dj.size());
   }
   PargemslrSolver solver;
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
   PargemslrSolverSetOption(solver, "ilu_droptol", "0");
   Check(SetupCode(A, solver) == PARGEMSLR_C_ERR_NUMERICAL, "overflow of the ILU", comm);
   PargemslrSolverDestroy(&solver);
}

static void TestSizes(MPI_Comm comm)
{
   struct { int nx, ny, nz; bool all_on_last; } sizes[] = {
      {0, 1, 1, false}, {1, 1, 1, false}, {2, 1, 1, false}, {3, 1, 1, true}, {10, 1, 1, false}, {9, 9, 9, true}};
   const Setting *settings[] = {kBj, kGemslr, kGemslrLocal, kEschur};
   for(size_t s = 0 ; s < sizeof(settings)/sizeof(settings[0]) ; s ++)
   {
      for(size_t k = 0 ; k < sizeof(sizes)/sizeof(sizes[0]) ; k ++)
      {
         char name[128];
         snprintf(name, sizeof(name), "size %dx%dx%d%s, setting %d", sizes[k].nx, sizes[k].ny, sizes[k].nz,
                  sizes[k].all_on_last ? " on the last rank" : "", (int)s);
         if(getenv("PARGEMSLR_CHECK_VERBOSE")) { fprintf(stderr, "%s\n", name); }
         TestMatrix<double> A = Convection<double>(comm, sizes[k].nx, sizes[k].ny, sizes[k].nz, 0.1, sizes[k].all_on_last);
         PargemslrSolver solver;
         PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
         SetOptions(solver, settings[s], comm);
         Check(!SetupCode(A, solver), name, comm);
         std::vector<double> b = TestVector(A), x(A.nloc, NAN);
         Check(!PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST), name, comm);
         bool finite = true;
         for(int i = 0 ; i < A.nloc ; i ++) { finite = finite && std::isfinite(x[i]); }
         Check(finite, name, comm);
         PargemslrSolverDestroy(&solver);
      }
   }
}

/* two solvers on different communicators at the same time, each on a part of the ranks */
static void TestCommunicators()
{
   int np, myid;
   MPI_Comm_size(MPI_COMM_WORLD, &np);
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);
   MPI_Comm part;
   int color = myid % 3 == 0;
   MPI_Comm_split(MPI_COMM_WORLD, color, -myid, &part);

   TestMatrix<double> A = Convection<double>(part, color ? 9 : 7, 8, 8, 0.2, false);
   TestMatrix<double> S = Convection<double>(MPI_COMM_SELF, 5 + myid, 5, 5, 0.1, false);
   std::vector<double> ba = TestVector(A), bs = TestVector(S), xa(A.nloc), xs(S.nloc), ya, ys;

   PargemslrSolver sa, ss;
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &sa);
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &ss);
   SetOptions(sa, kGemslr, part);
   SetOptions(ss, kNdSupernodal, part);
   Check(!SetupCode(A, sa), "setup on a part of the ranks", part);
   Check(!SetupCode(S, ss), "setup on one rank", part);
   ya = xa;
   ys = xs;
   for(int i = 0 ; i < 3 ; i ++)
   {
      Check(!PargemslrSolverApply(sa, ba.data(), i ? ya.data() : xa.data(), PARGEMSLR_C_HOST), "apply on a part of the ranks", part);
      Check(!PargemslrSolverApply(ss, bs.data(), i ? ys.data() : xs.data(), PARGEMSLR_C_HOST), "apply on one rank", part);
   }
   Check(Same(xa, ya) && Same(xs, ys), "two solvers", part);

   /* only some of the ranks call the library */
   if(color)
   {
      Check(!SetupCode(A, sa), "setup while other ranks are idle", part);
      PargemslrSolverApply(sa, ba.data(), ya.data(), PARGEMSLR_C_HOST);
      Check(Same(xa, ya), "setup again", part);
   }
   PargemslrSolverDestroy(&sa);
   MPI_Comm_free(&part);
   /* the solver keeps its own communicator */
   PargemslrSolverApply(ss, bs.data(), ys.data(), PARGEMSLR_C_HOST);
   Check(Same(xs, ys), "apply after another solver is destroyed", MPI_COMM_WORLD);
   PargemslrSolverDestroy(&ss);
   MPI_Allreduce(MPI_IN_PLACE, &g_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}

static void TestOptions(MPI_Comm comm, const char *inputs_parallel, const char *inputs_hypre)
{
   int myid;
   MPI_Comm_rank(comm, &myid);
   PargemslrSolver solver;
   char value[64], value2[64];
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);

   const int count = PargemslrOptionGetCount();
   for(int i = 0 ; i < count ; i ++)
   {
      const char *name, *values, *help;
      Check(!PargemslrOptionGetDescription(i, &name, &values, &help) && *name && *values && *help, "description", comm);
      Check(!PargemslrSolverGetOption(solver, name, value, sizeof(value)), name, comm);
      Check(!PargemslrSolverSetOption(solver, name, value), name, comm);
      Check(!PargemslrSolverGetOption(solver, name, value2, sizeof(value2)) && !strcmp(value, value2), name, comm);
      Check(PargemslrSolverSetOption(solver, name, "x1") == PARGEMSLR_C_ERR_OPTION, name, comm);
      Check(PargemslrSolverSetOption(solver, name, "") == PARGEMSLR_C_ERR_OPTION, name, comm);
      Check(PargemslrSolverSetOption(solver, name, "nan") == PARGEMSLR_C_ERR_OPTION, name, comm);
   }
   Check(PargemslrOptionGetDescription(count, NULL, NULL, NULL) == PARGEMSLR_C_ERR_ARGUMENT, "description out of range", comm);
   Check(!PargemslrSolverGetOption(solver, "print_level", value, sizeof(value)) && !strcmp(value, "0"), "no output by default", comm);

   for(const char *option : {"lr_rank_factor", "lr_arnoldi_factor", "lr_tol_eig", "lr_maxits"})
   {
      Check(!PargemslrSolverGetOption(solver, (std::string(option) + "1").c_str(), value, sizeof(value)) &&
            !PargemslrSolverGetOption(solver, (std::string(option) + "_a").c_str(), value2, sizeof(value2)) && !strcmp(value, value2),
            "same low-rank defaults for the whole matrix", comm);
   }

   Check(PargemslrSolverSetOption(solver, "no_such_option", "1") == PARGEMSLR_C_ERR_OPTION, "unknown option", comm);
   Check(PargemslrSolverSetOption(solver, "nlev_global", "0") == PARGEMSLR_C_ERR_OPTION, "nlev 0", comm);
   Check(PargemslrSolverSetOption(solver, "nlev_global", "2.5") == PARGEMSLR_C_ERR_OPTION, "nlev 2.5", comm);
   Check(PargemslrSolverSetOption(solver, "matching", "3") == PARGEMSLR_C_ERR_OPTION, "matching 3", comm);
   Check(PargemslrSolverSetOption(solver, "ilu_droptol", "-1") == PARGEMSLR_C_ERR_OPTION, "negative droptol", comm);
   Check(!PargemslrSolverSetOption(solver, "ILU_DropTol", "1e-5"), "case insensitive", comm);
   Check(!PargemslrSolverGetOption(solver, "ilu_droptol_s", value, sizeof(value)) && atof(value) == 1e-5, "droptol of all blocks", comm);
   Check(!PargemslrSolverSetOption(solver, "global_precond", "gemslr"), "case insensitive value", comm);
   Check(PargemslrSolverGetOption(solver, "global_precond", value, 3) == PARGEMSLR_C_ERR_ARGUMENT, "short buffer", comm);

   Check(PargemslrSolverSetOptionsFromFile(solver, "no_such_file") == PARGEMSLR_C_ERR_FILE, "missing file", comm);
   if(inputs_parallel)
   {
      struct { const char *name, *value; } expected[] = {
         {"global_precond", "GEMSLR"}, {"use_global_partition", "1"}, {"b_precond_top", "ILUT"}, {"c_precond", "BJILUT"},
         {"nlev_global", "5"}, {"nlev_local", "2"}, {"ncomp_global", "32"}, {"global_partition_option", "RKWAY"},
         {"ilu_droptol_c", "0.001"}, {"ilu_max_row_nnz_c", "200"}, {"ilu_lfil_c", "2"}, {"ilu_perm_option", "RCM"},
         {"lr_rank1", "32"}, {"lr_rank_a", "0"}, {"lr_tol_eig2", "0.001"}, {"lr_maxits2", "10"}, {"lr_maxits_a", "10"},
         {"inner_iter_tol", "1e-12"}, {"global_solve", "LU"}, {"print_level", "1"}, {"ilu_supernodal", "DEFAULT"},
         {"ilu_supernodal_fallback", "-1"}};
      Check(!PargemslrSolverSetOptionsFromFile(solver, inputs_parallel), "TESTS/parallel/inputs", comm);
      for(size_t i = 0 ; i < sizeof(expected)/sizeof(expected[0]) ; i ++)
      {
         Check(!PargemslrSolverGetOption(solver, expected[i].name, value, sizeof(value)) &&
               (!strcmp(value, expected[i].value) || (atof(value) != 0.0 && atof(value) == atof(expected[i].value))),
               (std::string("parallel inputs ") + expected[i].name).c_str(), comm);
      }
   }
   if(inputs_hypre)
   {
      struct { const char *name, *value; } expected[] = {
         {"use_global_partition", "0"}, {"b_precond_top", "ILUK"}, {"nlev_global", "5"}, {"ncomp_global", "16"},
         {"ilu_droptol_ef", "0.01"}, {"ilu_lfil_c", "0"}, {"lr_rank2", "50"}, {"lr_rank_factor1", "1.1"},
         {"lr_arnoldi_factor2", "3"}, {"inner_iter_maxits", "5"}, {"residual_correction", "0"}, {"gs_option", "0"},
         {"b_smoother", "MILU"}, {"print_level", "1"}, {"ilu_supernodal_fallback", "-1"}};
      Check(!PargemslrSolverSetOptionsFromFile(solver, inputs_hypre), "TESTS/hypre/inputs", comm);
      for(size_t i = 0 ; i < sizeof(expected)/sizeof(expected[0]) ; i ++)
      {
         Check(!PargemslrSolverGetOption(solver, expected[i].name, value, sizeof(value)) && !strcmp(value, expected[i].value),
               (std::string("hypre inputs ") + expected[i].name).c_str(), comm);
      }
   }

   /* an error in the file changes nothing */
   const char *badfile = "pargemslr_c_check_bad_inputs";
   if(myid == 0)
   {
      FILE *f = fopen(badfile, "w");
      fprintf(f, " BJ  1. global_precond\n 1\n ILUX  3. b_precond_top\n");
      fclose(f);
   }
   MPI_Barrier(comm);
   PargemslrSolverSetOption(solver, "global_precond", "ESCHUR");
   Check(PargemslrSolverSetOptionsFromFile(solver, badfile) == PARGEMSLR_C_ERR_FILE, "invalid file", comm);
   Check(!PargemslrSolverGetOption(solver, "global_precond", value, sizeof(value)) && !strcmp(value, "ESCHUR"),
         "invalid file changes nothing", comm);
   MPI_Barrier(comm);
   if(myid == 0) { remove(badfile); }

   /* files without the optional last line can have notes there */
   for(const char *inputs : {inputs_parallel, inputs_hypre})
   {
      const char *file = "pargemslr_c_check_note_inputs";
      for(const char *last : {"tuned in 2023\n", "ATUO"})
      {
         const bool note = last[0] == 't';
         if(!inputs) { continue; }
         if(myid == 0)
         {
            std::ifstream in(inputs);
            std::vector<std::string> lines;
            for(std::string line ; std::getline(in, line) ; ) { lines.push_back(line); }
            std::ofstream out(file);
            for(size_t i = 0 ; i + 1 < lines.size() ; i ++) { out << lines[i] << "\n"; }
            out << last;
            if(!note) { out << "  " << lines.size() << ". ilu_supernodal"; }
         }
         MPI_Barrier(comm);
         PargemslrSolverSetOption(solver, "ilu_supernodal", "NEVER");
         Check(PargemslrSolverSetOptionsFromFile(solver, file) == (note ? PARGEMSLR_C_SUCCESS : PARGEMSLR_C_ERR_FILE), "last line of the inputs", comm);
         Check(!PargemslrSolverGetOption(solver, "ilu_supernodal", value, sizeof(value)) && !strcmp(value, "NEVER"), "note keeps the option", comm);
         MPI_Barrier(comm);
         if(myid == 0) { remove(file); }
      }
   }
   PargemslrSolverDestroy(&solver);
}

static void TestManySetups(MPI_Comm comm)
{
   PargemslrSolver solver;
   PargemslrSolverCreate(PARGEMSLR_C_DOUBLE, &solver);
   SetOptions(solver, kGemslr, comm);
   bool ok = true;
   for(int i = 0 ; i < 200 && ok ; i ++)
   {
      TestMatrix<double> A = Convection<double>(comm, 5, 5, 4 + i % 3, 0.1, false);
      std::vector<double> b = TestVector(A), x(A.nloc);
      ok = !SetupCode(A, solver) && !PargemslrSolverApply(solver, b.data(), x.data(), PARGEMSLR_C_HOST);
   }
   Check(ok, "200 setups", comm);
   PargemslrSolverDestroy(&solver);
}

int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   int myid;
   MPI_Comm_rank(MPI_COMM_WORLD, &myid);

   /* the interface needs no PargemslrInit */
   TestOptions(MPI_COMM_WORLD, argc > 1 ? argv[1] : NULL, argc > 2 ? argv[2] : NULL);
   TestErrors(MPI_COMM_WORLD);
   TestOverflow(MPI_COMM_WORLD);
   TestSizes(MPI_COMM_WORLD);
   TestCommunicators();
   TestManySetups(MPI_COMM_WORLD);

   /* the C++ classes need it, both must work together */
   PargemslrInitMpi(MPI_COMM_WORLD);
   TestSameAsNative<double>(MPI_COMM_WORLD, "double");
   TestSameAsNative<float>(MPI_COMM_WORLD, "float");
   TestSameAsNative<complexd>(MPI_COMM_WORLD, "complexd");
   TestSameAsNative<complexs>(MPI_COMM_WORLD, "complexs");
   PargemslrFinalizeMpi();

   if(myid == 0)
   {
      printf("%s\n", g_failed ? "C interface checks failed" : "C interface checks passed");
   }
   MPI_Finalize();
   return g_failed != 0;
}
