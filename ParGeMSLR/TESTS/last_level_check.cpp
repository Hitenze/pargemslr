/* BJILUT2 and BJILUK2: with an exact ILU and a low-rank correction of full rank, the last level is solved exactly */
#include "pargemslr.hpp"
#include <cstdio>

using namespace pargemslr;

static int nfail = 0;

template <typename T>
static void CheckType(const char *type, double tol)
{
   typedef ParallelCsrMatrixClass<T>               Matrix;
   typedef ParallelVectorClass<T>                  Vector;
   typedef ParallelGemslrClass<Matrix, Vector, T>  Gemslr;

   parallel_log parlog;
   Matrix A;
   A.Laplacian(30, 30, 1, 1, parallel_log::_gsize, 1, 0.1, 0.1, 0.0, 0.0, parlog);
   Vector x, b;
   x.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Setup(A.GetNumRowsLocal(), true, parlog);
   b.Fill(T(1.0));

   for(int option : {(int)kGemslrCSolveBJILUT, (int)kGemslrCSolveBJILUT2, (int)kGemslrCSolveBJILUK2})
   {
      for(int nlev : {2, 3})
      {
         for(int order = 0; order <= 2; order++)
         {
            double params[PARGEMSLR_IO_SIZE];
            PargemslrSetDefaultParameterArray(params);
            params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = -1;
            params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND] = kGemslrGlobalPrecondGeMSLR;
            params[PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION] = 1;
            params[PARGEMSLR_IO_PRECOND_LOCAL_REPCOND3] = option;
            params[PARGEMSLR_IO_POLY_ORDER] = order;
            params[PARGEMSLR_IO_PREPOSS_NLEV_GLOBAL] = nlev;
            params[PARGEMSLR_IO_PREPOSS_NCOMP_GLOBAL] = 4;
            params[PARGEMSLR_IO_SCHUR_ENABLE] = 0;
            params[PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL] = 0.0;
            params[PARGEMSLR_IO_ILU_DROPTOL_C_GLOBAL] = 0.0;
            params[PARGEMSLR_IO_ILU_ROWNNZ_B_GLOBAL] = 2000;
            params[PARGEMSLR_IO_ILU_ROWNNZ_C_GLOBAL] = 2000;
            params[PARGEMSLR_IO_ILU_LFIL_C_GLOBAL] = 1000;
            params[PARGEMSLR_IO_LR_RANK1_GLOBAL] = 200;
            params[PARGEMSLR_IO_LR_RANK2_GLOBAL] = 200;
            Gemslr precond;
            FlexGmresClass<Matrix, Vector, T> solver;
            precond.SetWithParameterArray(params);
            precond.SetMatrix(A);
            solver.SetMatrix(A);
            solver.SetPreconditioner(precond);
            solver.SetPrintOption(-1);
            solver.SetMaxNumberIterations(50);
            solver.SetTolerance(tol);
            x.Fill(T());
            int err = solver.Setup(x, b);
            if(!err) err = solver.Solve(x, b);
            if(err || solver.GetNumberIterations() > 3)
            {
               nfail++;
               if(parallel_log::_grank == 0) printf("FAIL %s, option %d, %d levels, order %d: error %d, %d iterations\n", type, option, nlev, order, err, solver.GetNumberIterations());
            }
         }
      }
   }
}

int main(int argc, char **argv)
{
   PargemslrInit(&argc, &argv);
   CheckType<float>("float", 1e-04);
   CheckType<double>("double", 1e-10);
   CheckType<complexs>("complexs", 1e-04);
   CheckType<complexd>("complexd", 1e-10);
   if(parallel_log::_grank == 0) printf("%s\n", nfail ? "last level checks failed" : "last level checks passed");
   PargemslrFinalize();
   return nfail != 0;
}
