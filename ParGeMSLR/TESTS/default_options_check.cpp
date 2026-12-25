/* without SetWithParameterArray the options must have the defaults of the array: build the objects on memory with different contents */
#include "pargemslr.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <new>
#include <vector>

using namespace pargemslr;

typedef ParallelCsrMatrixClass<double>                                                    Matrix;
typedef ParallelVectorClass<double>                                                       Vector;
typedef CsrMatrixClass<double>                                                            LocalMatrix;
typedef SequentialVectorClass<double>                                                     LocalVector;
typedef FlexGmresClass<Matrix, Vector, double>                                            Solver;
typedef ParallelGemslrClass<Matrix, Vector, double>                                       Precond;
typedef FlexGmresClass<LocalMatrix, LocalVector, double>                                  LocalSolver;
typedef GemslrClass<LocalMatrix, LocalVector, double>                                     LocalPrecond;
typedef IluClass<LocalMatrix, LocalVector, double>                                        LocalIlu;

/* an object on memory filled with one byte */
template <typename ObjectType>
class FilledClass
{
private:
   std::vector<char> _buffer;
   void              *_place;
public:
   ObjectType        *_object;

   explicit FilledClass(int byte) : _buffer(sizeof(ObjectType) + 64)
   {
      Fill(byte);
      _object = new(_place) ObjectType();
   }
   FilledClass(int byte, const ObjectType &from) : _buffer(sizeof(ObjectType) + 64)
   {
      Fill(byte);
      _object = new(_place) ObjectType(from);
   }
   FilledClass(const FilledClass &) = delete;
   ~FilledClass() { _object->~ObjectType(); }
private:
   void Fill(int byte)
   {
      volatile char *p = _buffer.data();
      for(size_t i = 0; i < _buffer.size(); i++) p[i] = (char)byte;
      _place = _buffer.data() + 64 - (size_t)_buffer.data() % 64;
   }
};

static bool AllTrue(bool ok)
{
   int local = ok, global;
   MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
   return global != 0;
}

static bool Same(const std::vector<double> &a, const std::vector<double> &b)
{
   bool ok = a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(double)));
   for(double v : a) ok = ok && std::isfinite(v);
   return AllTrue(ok);
}

static std::vector<double> SolveParallel(Matrix &A, parallel_log &parlog, int byte, int global_precond, int b_precond,
                                         double *params)
{
   int n = A.GetNumRowsLocal();
   Vector x, b;
   x.Setup(n, true, parlog);
   b.Setup(n, true, parlog);
   b.Fill(1.0);

   pargemslr_global::_mersenne_twister_engine.seed(0);
   FilledClass<Precond> precond(byte);
   FilledClass<Solver>  solver(byte);
   if(params)
   {
      precond._object->SetWithParameterArray(params);
      solver._object->SetWithParameterArray(params);
   }
   precond._object->SetMatrix(A);
   if(global_precond >= 0) precond._object->SetGlobalPrecondOption(global_precond);
   precond._object->SetPreconditionerOptionB(b_precond);
   precond._object->SetPrintOption(-1);
   solver._object->SetMatrix(A);
   solver._object->SetPreconditioner(*precond._object);
   solver._object->SetPrintOption(-1);
   int err = solver._object->Setup(x, b);
   if(err == PARGEMSLR_SUCCESS) err = solver._object->Solve(x, b);
   std::vector<double> result(x.GetData(), x.GetData() + n);
   result.push_back(err == PARGEMSLR_SUCCESS ? solver._object->GetNumberIterations() : NAN);
   return result;
}

static std::vector<double> SolveSequential(LocalMatrix &A, int byte, int b_precond, double *params)
{
   int n = A.GetNumRowsLocal();
   LocalVector x, b;
   x.Setup(n, true);
   b.Setup(n, true);
   b.Fill(1.0);

   pargemslr_global::_mersenne_twister_engine.seed(0);
   FilledClass<LocalPrecond> precond(byte);
   FilledClass<LocalSolver>  solver(byte);
   if(params)
   {
      precond._object->SetWithParameterArray(params);
      solver._object->SetWithParameterArray(params);
   }
   precond._object->SetMatrix(A);
   precond._object->SetPreconditionerOptionB(b_precond);
   precond._object->SetPrintOption(-1);
   solver._object->SetMatrix(A);
   solver._object->SetPreconditioner(*precond._object);
   solver._object->SetPrintOption(-1);
   int err = solver._object->Setup(x, b);
   if(err == PARGEMSLR_SUCCESS) err = solver._object->Solve(x, b);
   std::vector<double> result(x.GetData(), x.GetData() + n);
   result.push_back(err == PARGEMSLR_SUCCESS ? solver._object->GetNumberIterations() : NAN);
   return result;
}

/* one step with the ILU alone */
static std::vector<double> SolveIlu(LocalMatrix &A, int byte, double *params)
{
   int n = A.GetNumRowsLocal();
   LocalVector x, b;
   x.Setup(n, true);
   b.Setup(n, true);
   b.Fill(1.0);
   FilledClass<LocalIlu> ilu(byte);
   if(params) ilu._object->SetWithParameterArray(params);
   ilu._object->SetMatrix(A);
   int err = ilu._object->Setup(x, b);
   if(err == PARGEMSLR_SUCCESS) err = ilu._object->Solve(x, b);
   std::vector<double> result(x.GetData(), x.GetData() + n);
   result.push_back(err == PARGEMSLR_SUCCESS ? ilu._object->GetNumNonzeros() : NAN);
   return result;
}

/* the Schur complement of a partial ILUT, also of a copy made before the setup */
static std::vector<double> PartialIlut(LocalMatrix &A, int byte, bool copy, double droptol_ef, double droptol_s)
{
   LocalVector x, b;
   FilledClass<LocalIlu> first(byte);
   if(droptol_ef >= 0.0) first._object->SetDropToleranceEF(droptol_ef);
   if(droptol_s >= 0.0) first._object->SetDropToleranceS(droptol_s);
   FilledClass<LocalIlu> second(~byte, *first._object);
   LocalIlu &ilu = copy ? *second._object : *first._object;
   ilu.SetMatrix(A);
   ilu.SetOption(kIluOptionPartialILUT);
   ilu.SetPermutationOption(kIluReorderingNo);
   ilu.SetNB(A.GetNumRowsLocal() / 2);
   std::vector<double> result;
   if(ilu.Setup(x, b) != PARGEMSLR_SUCCESS)
   {
      result.push_back(NAN);
      return result;
   }
   LocalMatrix &S = ilu.GetS();
   result.assign(S.GetData(), S.GetData() + S.GetNumNonzeros());
   result.push_back(S.GetNumNonzeros());
   return result;
}

int main(int argc, char **argv)
{
   int nfail = 0;
   PargemslrInit(&argc, &argv);
   {
      const int bytes[] = {0x00, 0x7f, 0xff};
      double params[PARGEMSLR_IO_SIZE];
      PargemslrSetDefaultParameterArray(params);
      parallel_log parlog;
      int np;
      MPI_Comm_size(MPI_COMM_WORLD, &np);
      Matrix A;
      A.Laplacian(12, 12, 12, 1, 1, np, 0.1, 0.2, 0.3, 0.1, parlog);
      A.SetupMatvec();
      LocalMatrix B;
      B.Laplacian(12, 12, 12, 0.1, 0.2, 0.3, 0.1);

      for(int global_precond : {-1, (int)kGemslrGlobalPrecondBJ, (int)kGemslrGlobalPrecondESMSLR, (int)kGemslrGlobalPrecondGeMSLR})
      {
         for(int b_precond : {(int)kGemslrBSolveILUT, (int)kGemslrBSolveILUK, (int)kGemslrBSolveGemslr})
         {
            std::vector<double> expected = SolveParallel(A, parlog, 0, global_precond, b_precond, params);
            for(int byte : bytes)
            {
               if(!Same(expected, SolveParallel(A, parlog, byte, global_precond, b_precond, NULL)))
               {
                  if(parallel_log::_grank == 0) printf("FAIL parallel, preconditioner %d, B %d, memory %02x\n", global_precond, b_precond, byte);
                  nfail++;
               }
            }
         }
      }

      for(int b_precond : {(int)kGemslrBSolveILUT, (int)kGemslrBSolveILUK, (int)kGemslrBSolveGemslr})
      {
         std::vector<double> expected = SolveSequential(B, 0, b_precond, params);
         for(int byte : bytes)
         {
            if(!Same(expected, SolveSequential(B, byte, b_precond, NULL)))
            {
               printf("FAIL sequential, B %d, memory %02x\n", b_precond, byte);
               nfail++;
            }
         }
      }

      for(int byte : bytes)
      {
         if(!Same(SolveIlu(B, 0, params), SolveIlu(B, byte, NULL)))
         {
            printf("FAIL ILU, memory %02x\n", byte);
            nfail++;
         }
      }

      std::vector<double> expected = PartialIlut(B, 0, false, params[PARGEMSLR_IO_ILU_DROPTOL_EF_LOCAL], params[PARGEMSLR_IO_ILU_DROPTOL_S_LOCAL]);
      std::vector<double> other = PartialIlut(B, 0, false, 1e-1, 1e-1);
      for(int byte : bytes)
      {
         if(!Same(expected, PartialIlut(B, byte, false, -1.0, -1.0)) || !Same(expected, PartialIlut(B, byte, true, -1.0, -1.0)) ||
            !Same(other, PartialIlut(B, byte, true, 1e-1, 1e-1)) || Same(expected, other))
         {
            printf("FAIL partial ILUT, memory %02x\n", byte);
            nfail++;
         }
      }
   }
   nfail = AllTrue(nfail == 0) ? 0 : 1;
   if(parallel_log::_grank == 0) printf(nfail ? "default options check failed\n" : "default options check passed\n");
   PargemslrFinalize();
   return nfail;
}
