/* the Matrix Market readers close the file when it is not valid */
#include "pargemslr.hpp"
#include "../SRC/utils/mmio.hpp"
#include <cstdio>
#include <string>
#include <unistd.h>

using namespace pargemslr;

/* not in mmio.hpp */
int mm_read_mtx_crd(char *fname, int *M, int *N, int *nz, int **I, int **J, double **val, MM_typecode *matcode);

static int nfail = 0;
static char name[64];

/* the lowest free file descriptor */
static int NextDescriptor()
{
   const int fd = dup(0);
   close(fd);
   return fd;
}

/* ok must be true on all ranks */
static void Check(bool ok, const char *type, const char *reader, const char *what)
{
   int local = ok, all;
   MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   if(!all)
   {
      nfail++;
      if(parallel_log::_grank == 0) printf("FAIL %s %s, %s\n", type, reader, what);
   }
}

static void WriteFile(const std::string &text)
{
   if(parallel_log::_grank == 0)
   {
      FILE *f = fopen(name, "w");
      if(f == NULL || fputs(text.c_str(), f) < 0) MPI_Abort(MPI_COMM_WORLD, 1);
      fclose(f);
   }
   MPI_Barrier(MPI_COMM_WORLD);
}

template <typename T>
static void CheckType(const char *type, const std::string &text, const char *what, bool vector, bool valid, parallel_log &parlog)
{
   WriteFile(text);
   const int fd = NextDescriptor();
   auto CheckReader = [&](const char *reader, int err)
   {
      const int fd_new = NextDescriptor();
      Check((err == PARGEMSLR_SUCCESS) == valid && fd_new == fd, type, reader, what);
      if(fd_new != fd)
      {
         close(fd);
      }
   };

   if(vector)
   {
      SequentialVectorClass<T> v;
      CheckReader("sequential vector", v.ReadFromMMFile(name, 1));
      ParallelVectorClass<T> pv;
      pv.Setup(3, true, parlog);
      CheckReader("parallel vector", pv.ReadFromSingleMMFile(name, 1));
      return;
   }
   CooMatrixClass<T> coo;
   CheckReader("COO", coo.ReadFromMMFile(name, 1));
   CsrMatrixClass<T> csr;
   CheckReader("CSR", csr.ReadFromMMFile(name, 1));
   ParallelCsrMatrixClass<T> A, B;
   CheckReader("parallel CSR", A.ReadFromSingleMMFile(name, 1, parlog));
   CheckReader("parallel CSR in parts", B.ReadFromSingleMMFileParallel(name, 1, parlog));
}

static void CheckAll(const std::string &text, const char *what, bool vector, bool valid, parallel_log &parlog)
{
   CheckType<float>("float", text, what, vector, valid, parlog);
   CheckType<double>("double", text, what, vector, valid, parlog);
   CheckType<complexs>("complexs", text, what, vector, valid, parlog);
   CheckType<complexd>("complexd", text, what, vector, valid, parlog);

   const int fd = NextDescriptor();
   int m, n, nz, *I = NULL, *J = NULL;
   double *val = NULL;
   MM_typecode matcode;
   mm_read_mtx_crd(name, &m, &n, &nz, &I, &J, &val, &matcode);
   free(I);
   free(J);
   free(val);
   I = J = NULL;
   val = NULL;
   mm_read_unsymmetric_sparse(name, &m, &n, &nz, &val, &I, &J);
   free(I);
   free(J);
   free(val);
   Check(NextDescriptor() == fd, "double", "mmio", what);
}

/* the caller owns the string of a type */
static void CheckTypeString()
{
   MM_typecode real = {'M', 'C', 'R', 'G'}, pattern = {'M', 'A', 'P', 'S'}, unknown = {'M', 'C', ' ', 'G'};
   char *s1 = mm_typecode_to_str(real), *s2 = mm_typecode_to_str(pattern);
   Check(s1 && s2 && std::string(s1) == "matrix coordinate real general" && std::string(s2) == "matrix array pattern symmetric",
         "mmio", "mm_typecode_to_str", "two strings");
   free(s1);
   free(s2);
   Check(mm_typecode_to_str(unknown) == NULL, "mmio", "mm_typecode_to_str", "unknown type");
   Check(mm_write_banner(stdout, unknown) == MM_UNSUPPORTED_TYPE, "mmio", "mm_write_banner", "unknown type");
   mm_print_unsupported(stdout, pattern);
   mm_print_unsupported(stdout, unknown);
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckTypeString();
   {
      parallel_log parlog;
      const int np = parallel_log::_gsize;
      snprintf(name, sizeof(name), "bad_files_check_%d.mtx", np);
      const std::string banner = "%%MatrixMarket matrix coordinate ";

      CheckAll(banner + "real general\n3 3 3\n1 1 1\n2 2 2\n3 3 3\n", "valid matrix", false, true, parlog);
      CheckAll(banner + "real symmetric\n3 3 3\n1 1 1\n2 2 2\n3 1 3\n", "valid symmetric matrix", false, true, parlog);
      CheckAll("not a matrix\n", "no banner", false, false, parlog);
      CheckAll(banner + "pattern general\n3 3 1\n1 1\n", "pattern matrix", false, false, parlog);
      CheckAll("%%MatrixMarket matrix array real general\n1 1\n1\n", "dense matrix", false, false, parlog);
      CheckAll(banner + "real general\n", "no size", false, false, parlog);
      CheckAll(banner + "real symmetric\n3 2 1\n1 1 1\n", "symmetric but not square", false, false, parlog);
      CheckAll(banner + "real general\n3 3 3\n1 1 1\n2 2 2\n", "missing entry", false, false, parlog);
      CheckAll(banner + "real general\n3 3 1\n4 1 1\n", "index out of range", false, false, parlog);

      char size[32];
      snprintf(size, sizeof(size), "%d 1 ", 3 * np);
      CheckAll(banner + "real general\n" + size + "2\n1 1 1\n3 1 3\n", "valid vector", true, true, parlog);
      CheckAll("not a vector\n", "no banner", true, false, parlog);
      CheckAll(banner + "pattern general\n" + size + "1\n1 1\n", "pattern vector", true, false, parlog);
      CheckAll(banner + "real general\n", "no size", true, false, parlog);
      CheckAll(banner + "real general\n" + size + "2\n1 1 1\n", "missing entry", true, false, parlog);
      CheckAll(banner + "real general\n" + size + "1\n99 1 1\n", "index out of range", true, false, parlog);
      snprintf(size, sizeof(size), "%d 2 ", 3 * np);
      CheckAll(banner + "real general\n" + size + "2\n1 1 1\n1 2 3\n", "two columns", true, false, parlog);

      MPI_Barrier(MPI_COMM_WORLD);
      if(parallel_log::_grank == 0) remove(name);
   }

   /* complex files, only the complex readers take them */
   {
      parallel_log parlog;
      const std::string banner = "%%MatrixMarket matrix coordinate complex general\n";
      const std::string bad[] = {"3 3 1\n1 1 1\n", "3 3 1\n4 1 1 1\n"};
      for(const std::string &text : bad)
      {
         CheckType<complexs>("complexs", banner + text, "bad complex matrix", false, false, parlog);
         CheckType<complexd>("complexd", banner + text, "bad complex matrix", false, false, parlog);
      }
      const std::string bad_vector[] = {"3 1 1\n1 1 1\n", "3 1 1\n4 1 1 1\n", "3 2 1\n1 1 1 1\n"};
      for(const std::string &text : bad_vector)
      {
         CheckType<complexs>("complexs", banner + text, "bad complex vector", true, false, parlog);
         CheckType<complexd>("complexd", banner + text, "bad complex vector", true, false, parlog);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      if(parallel_log::_grank == 0) remove(name);
   }
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "bad file checks failed" : "bad file checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
