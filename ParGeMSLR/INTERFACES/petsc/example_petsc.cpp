/**
 * @file example_petsc.cpp
 * @brief Convection-diffusion problem on the unit cube with PETSc and GeMSLR.
 * @details mpiexec -n 4 ./example_petsc -n 40 -ksp_type fgmres -pc_pargemslr_global_precond GEMSLR
 *             -pc_pargemslr_use_global_partition 1 -ksp_monitor
 */

#include <petscdmda.h>
#include <petscksp.h>
#include "pcpargemslr.h"

int main(int argc, char **argv)
{
   DM            da;
   DMDALocalInfo info;
   Mat           A;
   Vec           x, b;
   KSP           ksp;
   PC            pc;
   PetscInt      n = 40, its;
   PetscReal     wind = 20.0, norm;

   PetscFunctionBeginUser;
   PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
   PetscCall(PCParGeMSLRRegister());
   PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
   PetscCall(PetscOptionsGetReal(NULL, NULL, "-wind", &wind, NULL));

   /* -div(grad(u)) + wind * (u_x + u_y + u_z) = 1, u = 0 on the boundary */
   PetscCall(DMDACreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_STAR,
                          n, n, n, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 1, 1, NULL, NULL, NULL, &da));
   PetscCall(DMSetUp(da));
   PetscCall(DMCreateMatrix(da, &A));
   PetscCall(DMDAGetLocalInfo(da, &info));
   const PetscReal   h = 1.0 / (n + 1), c = 0.5 * wind * h;
   const PetscScalar lower = -1.0 - c, upper = -1.0 + c;
   for(PetscInt k = info.zs ; k < info.zs + info.zm ; k ++)
   {
      for(PetscInt j = info.ys ; j < info.ys + info.ym ; j ++)
      {
         for(PetscInt i = info.xs ; i < info.xs + info.xm ; i ++)
         {
            MatStencil  row = {k, j, i, 0};
            MatStencil  cols[7] = {{k, j, i, 0}, {k, j, i-1, 0}, {k, j, i+1, 0}, {k, j-1, i, 0},
                                   {k, j+1, i, 0}, {k-1, j, i, 0}, {k+1, j, i, 0}};
            PetscScalar vals[7] = {6.0, lower, upper, lower, upper, lower, upper};
            /* neighbors outside of the grid are ignored */
            for(int m = 1 ; m < 7 ; m ++)
            {
               if(cols[m].i < 0 || cols[m].i >= n) { cols[m].i = -1; }
               if(cols[m].j < 0 || cols[m].j >= n) { cols[m].j = -1; }
               if(cols[m].k < 0 || cols[m].k >= n) { cols[m].k = -1; }
            }
            PetscCall(MatSetValuesStencil(A, 1, &row, 7, cols, vals, INSERT_VALUES));
         }
      }
   }
   PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
   PetscCall(MatCreateVecs(A, &x, &b));
   PetscCall(VecSet(b, h*h));

   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetType(ksp, KSPFGMRES));
   PetscCall(KSPSetTolerances(ksp, 1e-8, PETSC_CURRENT, PETSC_CURRENT, PETSC_CURRENT));
   PetscCall(KSPSetOperators(ksp, A, A));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PCSetType(pc, PCPARGEMSLR));
   PetscCall(PCParGeMSLRSetOption(pc, "ilu_droptol", "1e-3"));
   PetscCall(KSPSetFromOptions(ksp));
   PetscCall(KSPSolve(ksp, b, x));

   PetscCall(KSPGetIterationNumber(ksp, &its));
   PetscCall(KSPGetResidualNorm(ksp, &norm));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Iterations %" PetscInt_FMT ", residual norm %.3e\n", its, (double)norm));

   PetscCall(KSPDestroy(&ksp));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscCall(MatDestroy(&A));
   PetscCall(DMDestroy(&da));
   PetscCall(PetscFinalize());
   return 0;
}
