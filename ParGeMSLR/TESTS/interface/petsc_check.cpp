/**
 * @file petsc_check.cpp
 * @brief Tests of the PETSc interface against the C++ classes.
 */

#include "pcpargemslr.h"
#include <petscksp.h>

#if defined(PETSC_USE_COMPLEX)
static inline void SetValue(PetscScalar &a, double re, double im) { a = PetscCMPLX((PetscReal)re, (PetscReal)im); }
#endif
#include "native_solve.hpp"
#include "test_matrix.hpp"

#include <cstring>
#include <string>

#if defined(PETSC_USE_COMPLEX)
static const PargemslrScalarType kType = sizeof(PetscReal) == sizeof(double) ? PARGEMSLR_C_COMPLEX_DOUBLE : PARGEMSLR_C_COMPLEX_FLOAT;
#else
static const PargemslrScalarType kType = sizeof(PetscReal) == sizeof(double) ? PARGEMSLR_C_DOUBLE : PARGEMSLR_C_FLOAT;
#endif

static int g_failed = 0;

static PetscErrorCode Check(bool ok, const char *name)
{
   int local = ok ? 1 : 0, global;

   PetscFunctionBeginUser;
   PetscCallMPI(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, PETSC_COMM_WORLD));
   if(!global)
   {
      g_failed ++;
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "FAILED: %s\n", name));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateMatrix(const TestMatrix<PetscScalar> &A, MatType type, Mat *mat)
{
   PetscFunctionBeginUser;
   PetscCall(MatCreate(A.comm, mat));
   PetscCall(MatSetSizes(*mat, A.nloc, A.nloc, (PetscInt)A.n, (PetscInt)A.n));
   PetscCall(MatSetType(*mat, type));
   PetscCall(MatSetUp(*mat));
   for(int i = 0 ; i < A.nloc ; i ++)
   {
      PetscInt row = (PetscInt)A.start + i;
      for(int k = A.di[i] ; k < A.di[i+1] ; k ++)
      {
         PetscInt col = (PetscInt)A.start + A.dj[k];
         PetscCall(MatSetValues(*mat, 1, &row, 1, &col, &A.da[k], INSERT_VALUES));
      }
      for(int k = A.oi[i] ; k < A.oi[i+1] ; k ++)
      {
         PetscInt col = (PetscInt)A.map[A.oj[k]];
         PetscCall(MatSetValues(*mat, 1, &row, 1, &col, &A.oa[k], INSERT_VALUES));
      }
   }
   PetscCall(MatAssemblyBegin(*mat, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(*mat, MAT_FINAL_ASSEMBLY));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetVector(Vec v, const std::vector<PetscScalar> &values)
{
   PetscScalar *array;

   PetscFunctionBeginUser;
   PetscCall(VecGetArrayWrite(v, &array));
   std::copy(values.begin(), values.end(), array);
   PetscCall(VecRestoreArrayWrite(v, &array));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SameVector(Vec v, const std::vector<PetscScalar> &values, bool *same)
{
   const PetscScalar *array;

   PetscFunctionBeginUser;
   PetscCall(VecGetArrayRead(v, &array));
   *same = values.empty() || !memcmp(array, values.data(), values.size()*sizeof(PetscScalar));
   PetscCall(VecRestoreArrayRead(v, &array));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestSolve(const char *inputs, MatType type, bool all_on_last)
{
   TestMatrix<PetscScalar>  A = Convection<PetscScalar>(PETSC_COMM_WORLD, 20, 21, 22, 0.3, all_on_last);
   TestMatrix<PetscScalar>  C = Convection<PetscScalar>(PETSC_COMM_WORLD, 20, 21, 22, -0.1, all_on_last);
   std::vector<PetscScalar> b_values = TestVector(A), x_native(A.nloc), z_native(A.nloc);
   const double             tol = sizeof(PetscReal) == sizeof(double) ? 1e-8 : 1e-4;
   Mat                      mat, mat2;
   Vec                      x, b, r;
   KSP                      ksp;
   PC                       pc;
   PetscInt                 its;
   PetscReal                norm_r, norm_b;
   KSPConvergedReason       reason;
   bool                     same;

   PetscFunctionBeginUser;
   PargemslrMatrix view = A.View();
   int its_native = NativeSolve(kType, view, inputs, tol, 50, 200, b_values.data(), x_native.data(), z_native.data());
   PetscCall(Check(its_native > 0, "native solve"));

   PetscCall(CreateMatrix(A, type, &mat));
   PetscCall(CreateMatrix(C, type, &mat2));
   PetscCall(MatCreateVecs(mat, &x, &b));
   PetscCall(VecDuplicate(b, &r));
   PetscCall(SetVector(b, b_values));

   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetType(ksp, KSPFGMRES));
   PetscCall(KSPGMRESSetRestart(ksp, 50));
#if PETSC_VERSION_LT(3, 26, 0)
   PetscCall(KSPGMRESSetOrthogonalization(ksp, KSPGMRESModifiedGramSchmidtOrthogonalization));
#else
   PetscCall(KSPOrthogonalizationSet(ksp, KSPOrthogonalizationModifiedGramSchmidt));
#endif
   PetscCall(KSPSetTolerances(ksp, (PetscReal)tol, PETSC_CURRENT, PETSC_CURRENT, 200));
   PetscCall(KSPSetOperators(ksp, mat, mat));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PCSetType(pc, PCPARGEMSLR));
   PetscCall(PCParGeMSLRSetOptionsFromFile(pc, inputs));
   PetscCall(PCParGeMSLRSetOption(pc, "print_level", "0"));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetIterationNumber(ksp, &its));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(MatMult(mat, x, r));
   PetscCall(VecAYPX(r, -1.0, b));
   PetscCall(VecNorm(r, NORM_2, &norm_r));
   PetscCall(VecNorm(b, NORM_2, &norm_b));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "PETSc %s: %" PetscInt_FMT " iterations, residual %.2e, C++ classes: %d iterations\n",
                         type, its, (double)(norm_r/norm_b), its_native));
   PetscCall(Check(reason > 0, "converged"));
   PetscCall(Check(its == its_native, "same iterations as the C++ classes"));
   PetscCall(Check(norm_r <= 2*tol*norm_b, "residual"));

   PetscCall(PCApply(pc, b, x));
   PetscCall(SameVector(x, z_native, &same));
   PetscCall(Check(same, "same preconditioner as the C++ classes"));

   /* other values, then the first matrix again */
   PetscCall(KSPSetOperators(ksp, mat2, mat2));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(Check(reason > 0, "new operator"));
   PetscCall(MatCopy(mat, mat2, SAME_NONZERO_PATTERN));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(PCApply(pc, b, x));
   PetscCall(SameVector(x, z_native, &same));
   PetscCall(Check(same, "new values in the same matrix"));
   PetscCall(KSPReset(ksp));
   PetscCall(KSPSetOperators(ksp, mat, mat));
   PetscCall(KSPSetUp(ksp));
   PetscCall(PCApply(pc, b, x));
   PetscCall(SameVector(x, z_native, &same));
   PetscCall(Check(same, "KSPReset keeps the options"));

   PetscCall(KSPDestroy(&ksp));
   PetscCall(MatDestroy(&mat));
   PetscCall(MatDestroy(&mat2));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscCall(VecDestroy(&r));
   PetscFunctionReturn(PETSC_SUCCESS);
}

/* options from the database, with a prefix, and on a part of the ranks */
static PetscErrorCode TestOptions(void)
{
   TestMatrix<PetscScalar> A = Convection<PetscScalar>(PETSC_COMM_WORLD, 10, 10, 10, 0.1, false);
   Mat                mat;
   Vec                x, b;
   KSP                ksp;
   PC                 pc, sub_pc;
   KSP               *sub_ksp;
   PetscBool          is_type;
   KSPConvergedReason reason;
   PetscViewer        viewer;

   PetscFunctionBeginUser;
   PetscCall(CreateMatrix(A, MATAIJ, &mat));
   PetscCall(MatCreateVecs(mat, &x, &b));
   PetscCall(VecSet(b, 1.0));
   PetscCall(PetscOptionsSetValue(NULL, "-t_ksp_type", "fgmres"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_type", "pargemslr"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_global_precond", "GEMSLR"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_nlev_global", "3"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_lr_rank1", "7"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_use_global_partition", "1"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_ilu_droptol", "1e-3"));
   PetscCall(PetscOptionsSetValue(NULL, "-t_pc_pargemslr_ilu_droptol_c", "1e-4"));
   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetOptionsPrefix(ksp, "t_"));
   PetscCall(KSPSetOperators(ksp, mat, mat));
   PetscCall(KSPSetFromOptions(ksp));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(Check(reason > 0, "options database"));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCPARGEMSLR, &is_type));
   PetscCall(Check(is_type, "-pc_type pargemslr"));

   PetscCall(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
   PetscCall(PetscViewerSetType(viewer, PETSCVIEWERASCII));
   PetscCall(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
   PetscCall(PetscViewerFileSetName(viewer, "petsc_check_view.txt"));
   PetscCall(PCView(pc, viewer));
   PetscCall(PetscViewerDestroy(&viewer));
   {
      char  text[4096] = "";
      FILE *file = NULL;
      int   myid;
      PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &myid));
      if(myid == 0)
      {
         file = fopen("petsc_check_view.txt", "r");
         size_t length = file ? fread(text, 1, sizeof(text)-1, file) : 0;
         text[length] = '\0';
         if(file) { fclose(file); }
         remove("petsc_check_view.txt");
      }
      PetscCall(Check(myid != 0 || (strstr(text, "global_precond: GEMSLR") && strstr(text, "lr_rank1: 7") &&
                      strstr(text, "ilu_droptol_b: 0.001") && strstr(text, "ilu_droptol_c: 0.0001")), "PCView"));
   }
   PetscCall(KSPDestroy(&ksp));

   /* as the local solver of block Jacobi: one solver on each rank */
   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetType(ksp, KSPFGMRES));
   PetscCall(KSPSetOperators(ksp, mat, mat));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PCSetType(pc, PCBJACOBI));
   PetscCall(KSPSetUp(ksp));
   PetscCall(PCBJacobiGetSubKSP(pc, NULL, NULL, &sub_ksp));
   PetscCall(KSPGetPC(sub_ksp[0], &sub_pc));
   PetscCall(PCSetType(sub_pc, PCPARGEMSLR));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(Check(reason > 0, "in PCBJACOBI"));
   PetscCall(KSPDestroy(&ksp));

   PetscCall(MatDestroy(&mat));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestErrors(void)
{
   TestMatrix<PetscScalar> A = Convection<PetscScalar>(PETSC_COMM_WORLD, 6, 6, 6, 0.1, false);
   Mat                mat, overflow;
   Vec                x, b;
   KSP                ksp;
   PC                 pc;
   KSPConvergedReason reason;
   PetscErrorCode     ierr;
   PetscInt           first, last;

   PetscFunctionBeginUser;
   PetscCall(CreateMatrix(A, MATAIJ, &mat));
   PetscCall(MatCreateVecs(mat, &x, &b));
   PetscCall(VecSet(b, 1.0));
   PetscCall(PCCreate(PETSC_COMM_WORLD, &pc));
   PetscCall(PCSetType(pc, PCPARGEMSLR));
   PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
   ierr = PCParGeMSLRSetOption(pc, "no_such_option", "1");
   PetscCall(Check(ierr != PETSC_SUCCESS, "unknown option"));
   ierr = PCParGeMSLRSetOption(pc, "nlev_global", "abc");
   PetscCall(Check(ierr != PETSC_SUCCESS, "invalid value"));
   ierr = PCParGeMSLRSetOptionsFromFile(pc, "no_such_file");
   PetscCall(Check(ierr != PETSC_SUCCESS, "missing file"));
   PetscCall(PetscPopErrorHandler());
   PetscCall(PCSetOperators(pc, mat, mat));
   PetscCall(PCSetUp(pc));
   PetscCall(PCApply(pc, b, x));

   /* the functions do nothing for another PC type */
   PetscCall(PCSetType(pc, PCJACOBI));
   PetscCall(PCParGeMSLRSetOption(pc, "nlev_global", "2"));
   PetscCall(PCDestroy(&pc));

   PetscCall(MatDestroy(&mat));

   /* an ILU that overflows: dense blocks with a small diagonal */
   const PetscReal large = PetscPowReal(PETSC_MAX_REAL, 0.65);
   PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, 40, 40, PETSC_DETERMINE, PETSC_DETERMINE, 4, NULL, 0, NULL, &overflow));
   PetscCall(MatGetOwnershipRange(overflow, &first, &last));
   for(PetscInt i = first ; i < last ; i ++)
   {
      for(PetscInt j = i - i % 4 ; j < i - i % 4 + 4 ; j ++)
      {
         PetscCall(MatSetValue(overflow, i, j, i == j ? 1.0 : large, INSERT_VALUES));
      }
   }
   PetscCall(MatAssemblyBegin(overflow, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(overflow, MAT_FINAL_ASSEMBLY));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscCall(MatCreateVecs(overflow, &x, &b));
   PetscCall(VecSet(b, 1.0));
   PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
   PetscCall(KSPSetType(ksp, KSPFGMRES));
   PetscCall(KSPSetOperators(ksp, overflow, overflow));
   PetscCall(KSPGetPC(ksp, &pc));
   PetscCall(PCSetType(pc, PCPARGEMSLR));
   PetscCall(PCParGeMSLRSetOption(pc, "ilu_droptol", "0"));
   PetscCall(PCParGeMSLRSetOption(pc, "ilu_perm_option", "NO"));
   PetscCall(KSPSolve(ksp, b, x));
   PetscCall(KSPGetConvergedReason(ksp, &reason));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ILU overflow: %s\n", KSPConvergedReasons[reason]));
   PetscCall(Check(reason == KSP_DIVERGED_PC_FAILED, "ILU overflow is KSP_DIVERGED_PC_FAILED"));
   PetscCall(KSPDestroy(&ksp));
   PetscCall(MatDestroy(&overflow));
   PetscCall(VecDestroy(&x));
   PetscCall(VecDestroy(&b));
   PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
   PetscMPIInt np;

   PetscFunctionBeginUser;
   PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
   PetscCall(PCParGeMSLRRegister());
   PetscCheck(argc >= 2, PETSC_COMM_WORLD, PETSC_ERR_USER, "usage: %s TESTS/parallel/inputs [other inputs]", argv[0]);
   PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &np));
   for(int i = 1 ; i < argc && argv[i][0] != '-' ; i ++)
   {
      PetscCall(TestSolve(argv[i], MATAIJ, false));
   }
   PetscCall(TestSolve(argv[1], MATMPIAIJ, true));
   PetscCall(TestSolve(argv[1], MATBAIJ, false));
   PetscCall(TestOptions());
   PetscCall(TestErrors());
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\n", g_failed ? "PETSc interface checks failed" : "PETSc interface checks passed"));
   PetscCall(PetscFinalize());
   return g_failed != 0;
}
