/**
 * @file petsc_plugin_check.cpp
 * @brief A PETSc program without ParGeMSLR code, to test -dll_append and -pc_type pargemslr.
 */

#include <petscksp.h>

int main(int argc, char **argv)
{
   Mat                A;
   Vec                x, b;
   KSP                ksp;
   PC                 pc;
   PCType             type;
   KSPConvergedReason reason;
   PetscInt           n = 60, first, last, its;
   PetscBool          is_pargemslr;

   PetscFunctionBeginUser;
   PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
   PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, n*n, n*n, 5, NULL, 5, NULL, &A));
   PetscCall(MatGetOwnershipRange(A, &first, &last));
   for(PetscInt row = first ; row < last ; row ++)
   {
      PetscInt i = row / n, j = row % n;
      PetscCall(MatSetValue(A, row, row, 4.0, INSERT_VALUES));
      if(i > 0)   { PetscCall(MatSetValue(A, row, row - n, -1.0, INSERT_VALUES)); }
      if(i < n-1) { PetscCall(MatSetValue(A, row, row + n, -1.0, INSERT_VALUES)); }
      if(j > 0)   { PetscCall(MatSetValue(A, row, row - 1, -1.0, INSERT_VALUES)); }
      if(j < n-1) { PetscCall(MatSetValue(A, row, row + 1, -1.0, INSERT_VALUES)); }
   }
   PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
   PetscCall(MatCreateVecs(A, &x, &b));
   PetscCall(VecSet(b, 1.0));
   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetOperators(ksp, A, A));
   PetscCall(KSPSetFromOptions(ksp));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PCGetType(pc, &type));
   PetscCall(PetscStrcmp(type, "pargemslr", &is_pargemslr));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(KSPGetIterationNumber(ksp, &its));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %s, %" PetscInt_FMT " iterations\n", type, KSPConvergedReasons[reason], its));
   PetscCall(KSPDestroy(&ksp));
   PetscCall(MatDestroy(&A));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscCall(PetscFinalize());
   return !(is_pargemslr && reason > 0);
}
