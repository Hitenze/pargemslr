/**
 * @file pcpargemslr.cpp
 * @brief GeMSLR as a PETSc preconditioner.
 */

#include "pcpargemslr.h"
#include "pargemslr_c.h"

#include <petsc/private/pcimpl.h>
#include <petscmat.h>

#include <cstring>

#if !defined(PETSC_USE_REAL_DOUBLE) && !defined(PETSC_USE_REAL_SINGLE)
#error "The ParGeMSLR interface supports single and double precision only"
#endif

typedef struct
{
   PargemslrSolver solver;
} PC_ParGeMSLR;

/* a CSR block of an AIJ matrix, with int indices */
typedef struct
{
   Mat                mat;
   PetscInt           n;
   const PetscInt    *ia, *ja;
   const PetscScalar *a;
   int               *row_ptr, *cols;
} AIJBlock;

static PetscErrorCode ToInt(PetscInt length, const PetscInt *in, int **out)
{
   PetscFunctionBegin;
   PetscCall(PetscMalloc1(length, out));
   for(PetscInt i = 0 ; i < length ; i ++)
   {
      PetscCheck(in[i] <= PETSC_INT32_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "The local matrix is too large for 32-bit indices");
      (*out)[i] = (int)in[i];
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode AIJBlockGet(Mat mat, AIJBlock *block)
{
   PetscBool done;

   PetscFunctionBegin;
   block->mat = mat;
   PetscCall(MatGetRowIJ(mat, 0, PETSC_FALSE, PETSC_FALSE, &block->n, &block->ia, &block->ja, &done));
   PetscCheck(done, PETSC_COMM_SELF, PETSC_ERR_SUP, "Cannot get the row structure of the matrix");
   PetscCall(MatSeqAIJGetArrayRead(mat, &block->a));
   PetscCall(ToInt(block->n + 1, block->ia, &block->row_ptr));
   PetscCall(ToInt(block->ia[block->n], block->ja, &block->cols));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode AIJBlockRestore(AIJBlock *block)
{
   PetscBool done;

   PetscFunctionBegin;
   PetscCall(PetscFree(block->row_ptr));
   PetscCall(PetscFree(block->cols));
   PetscCall(MatSeqAIJRestoreArrayRead(block->mat, &block->a));
   PetscCall(MatRestoreRowIJ(block->mat, 0, PETSC_FALSE, PETSC_FALSE, &block->n, &block->ia, &block->ja, &done));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetUp_ParGeMSLR(PC pc)
{
   PC_ParGeMSLR   *data = (PC_ParGeMSLR*)pc->data;
   Mat             A = pc->pmat, converted = NULL, Ad, Ao = NULL;
   const PetscInt *garray = NULL;
   PetscInt        nrow, ncol, nrow_global, row_start, col_start, ncol_offd = 0;
   PetscBool       is_seqaij, is_mpiaij;
   PetscMPIInt     same_partition;
   AIJBlock        diag, offd;
   int            *no_rows = NULL;
   long int       *offd_map;
   PargemslrMatrix matrix;
   int             err;

   PetscFunctionBegin;
   PetscCall(PetscObjectBaseTypeCompare((PetscObject)A, MATSEQAIJ, &is_seqaij));
   PetscCall(PetscObjectBaseTypeCompare((PetscObject)A, MATMPIAIJ, &is_mpiaij));
   if(!is_seqaij && !is_mpiaij)
   {
      PetscCall(MatConvert(A, MATAIJ, MAT_INITIAL_MATRIX, &converted));
      A = converted;
      PetscCall(PetscObjectBaseTypeCompare((PetscObject)A, MATMPIAIJ, &is_mpiaij));
   }

   PetscCall(MatGetLocalSize(A, &nrow, &ncol));
   PetscCall(MatGetSize(A, &nrow_global, NULL));
   PetscCall(MatGetOwnershipRange(A, &row_start, NULL));
   PetscCall(MatGetOwnershipRangeColumn(A, &col_start, NULL));
   same_partition = nrow == ncol && row_start == col_start;
   PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &same_partition, 1, MPI_INT, MPI_MIN, PetscObjectComm((PetscObject)A)));
   PetscCheck(same_partition, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_SIZ, "The rows and the columns must have the same partition");

   if(is_mpiaij)
   {
      PetscCall(MatMPIAIJGetSeqAIJ(A, &Ad, &Ao, &garray));
      PetscCall(MatGetSize(Ao, NULL, &ncol_offd));
      PetscCall(AIJBlockGet(Ao, &offd));
   }
   else
   {
      Ad = A;
      PetscCall(PetscCalloc1(nrow + 1, &no_rows));
   }
   PetscCall(AIJBlockGet(Ad, &diag));
   PetscCall(PetscMalloc1(ncol_offd, &offd_map));
   for(PetscInt i = 0 ; i < ncol_offd ; i ++)
   {
      offd_map[i] = (long int)garray[i];
   }

   matrix.comm        = PetscObjectComm((PetscObject)A);
   matrix.nrow_global = (long int)nrow_global;
   matrix.row_start   = (long int)row_start;
   matrix.nrow_local  = (int)nrow;
   matrix.diag_i      = diag.row_ptr;
   matrix.diag_j      = diag.cols;
   matrix.diag_a      = diag.a;
   matrix.ncol_offd   = (int)ncol_offd;
   matrix.offd_i      = Ao ? offd.row_ptr : no_rows;
   matrix.offd_j      = Ao ? offd.cols : NULL;
   matrix.offd_a      = Ao ? offd.a : NULL;
   matrix.offd_map    = offd_map;
   matrix.location    = PARGEMSLR_C_HOST;
   err = PargemslrSolverSetup(data->solver, &matrix);

   PetscCall(PetscFree(offd_map));
   PetscCall(PetscFree(no_rows));
   PetscCall(AIJBlockRestore(&diag));
   if(Ao)
   {
      PetscCall(AIJBlockRestore(&offd));
   }
   PetscCall(MatDestroy(&converted));

   pc->failedreason = PC_NOERROR;
   if(err == PARGEMSLR_C_ERR_NUMERICAL && !pc->erroriffailure)
   {
      /* like the factorizations in PETSc: KSPSolve ends with KSP_DIVERGED_PC_FAILED */
      PetscCall(PetscInfo(pc, "ParGeMSLR: %s\n", PargemslrSolverGetErrorMessage(data->solver)));
      pc->failedreason = PC_FACTOR_OTHER;
   }
   else
   {
      PetscCheck(!err, PetscObjectComm((PetscObject)pc), PETSC_ERR_LIB, "ParGeMSLR: %s", PargemslrSolverGetErrorMessage(data->solver));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApply_ParGeMSLR(PC pc, Vec b, Vec x)
{
   PC_ParGeMSLR      *data = (PC_ParGeMSLR*)pc->data;
   const PetscScalar *b_array;
   PetscScalar       *x_array;
   int                err;

   PetscFunctionBegin;
   PetscCall(VecGetArrayRead(b, &b_array));
   PetscCall(VecGetArrayWrite(x, &x_array));
   err = PargemslrSolverApply(data->solver, b_array, x_array, PARGEMSLR_C_HOST);
   PetscCall(VecRestoreArrayWrite(x, &x_array));
   PetscCall(VecRestoreArrayRead(b, &b_array));
   PetscCheck(!err, PetscObjectComm((PetscObject)pc), PETSC_ERR_LIB, "ParGeMSLR: %s", PargemslrSolverGetErrorMessage(data->solver));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCReset_ParGeMSLR(PC pc)
{
   PetscFunctionBegin;
   PargemslrSolverReset(((PC_ParGeMSLR*)pc->data)->solver);
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCDestroy_ParGeMSLR(PC pc)
{
   PetscFunctionBegin;
   PargemslrSolverDestroy(&((PC_ParGeMSLR*)pc->data)->solver);
   PetscCall(PetscFree(pc->data));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCParGeMSLRSetOption_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCParGeMSLRSetOptionsFromFile_C", NULL));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCParGeMSLRSetOption_ParGeMSLR(PC pc, const char name[], const char value[])
{
   PargemslrSolver solver = ((PC_ParGeMSLR*)pc->data)->solver;

   PetscFunctionBegin;
   PetscCheck(!PargemslrSolverSetOption(solver, name, value), PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_OUTOFRANGE, "ParGeMSLR: %s", PargemslrSolverGetErrorMessage(solver));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCParGeMSLRSetOptionsFromFile_ParGeMSLR(PC pc, const char filename[])
{
   PargemslrSolver solver = ((PC_ParGeMSLR*)pc->data)->solver;

   PetscFunctionBegin;
   PetscCheck(!PargemslrSolverSetOptionsFromFile(solver, filename), PetscObjectComm((PetscObject)pc), PETSC_ERR_FILE_OPEN, "ParGeMSLR: %s", PargemslrSolverGetErrorMessage(solver));
   PetscFunctionReturn(PETSC_SUCCESS);
}

#if PETSC_VERSION_LT(3,23,0)
static PetscErrorCode PCSetFromOptions_ParGeMSLR(PC pc, PetscOptionItems *PetscOptionsObject)
#else
static PetscErrorCode PCSetFromOptions_ParGeMSLR(PC pc, PetscOptionItems PetscOptionsObject)
#endif
{
   PargemslrSolver solver = ((PC_ParGeMSLR*)pc->data)->solver;
   char            option[128], text[256], current[64], value[64], filename[PETSC_MAX_PATH_LEN];
   PetscBool       set;

   PetscFunctionBegin;
   PetscOptionsHeadBegin(PetscOptionsObject, "ParGeMSLR options");
   PetscCall(PetscOptionsString("-pc_pargemslr_options_file", "File in the format of TESTS/parallel/inputs, read before the other options", "PCParGeMSLRSetOptionsFromFile", NULL, filename, sizeof(filename), &set));
   if(set)
   {
      PetscCall(PCParGeMSLRSetOptionsFromFile_ParGeMSLR(pc, filename));
   }
   for(int i = 0 ; i < PargemslrOptionGetCount() ; i ++)
   {
      const char *name, *values, *help;
      PargemslrOptionGetDescription(i, &name, &values, &help);
      PargemslrSolverGetOption(solver, name, current, sizeof(current));
      PetscCall(PetscSNPrintf(option, sizeof(option), "-pc_pargemslr_%s", name));
      PetscCall(PetscSNPrintf(text, sizeof(text), "%s (%s)", help, values));
      PetscCall(PetscOptionsString(option, text, "PCParGeMSLRSetOption", current, value, sizeof(value), &set));
      if(set)
      {
         PetscCall(PCParGeMSLRSetOption_ParGeMSLR(pc, name, value));
      }
   }
   PetscOptionsHeadEnd();
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCView_ParGeMSLR(PC pc, PetscViewer viewer)
{
   PargemslrSolver   solver = ((PC_ParGeMSLR*)pc->data)->solver;
   PargemslrInfo     info;
   PetscBool         is_ascii;
   PetscViewerFormat format;
   char              value[64];

   PetscFunctionBegin;
   PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &is_ascii));
   if(!is_ascii)
   {
      PetscFunctionReturn(PETSC_SUCCESS);
   }
   if(!PargemslrSolverGetInfo(solver, &info))
   {
      PetscCall(PetscViewerASCIIPrintf(viewer, "  nonzeros: matrix %ld, ILU %ld, low-rank correction %ld\n", info.nnz_matrix, info.nnz_ilu, info.nnz_lowrank));
   }
   /* the main options, or all of them with ::ascii_info_detail */
   PetscCall(PetscViewerGetFormat(viewer, &format));
   const char *main_options[] = {"global_precond", "ilu_droptol_b", "ilu_droptol_c", "use_global_partition", "nlev_global",
                                 "ncomp_global", "lr_rank1", "lr_rank2", "inner_iteration"};
   PargemslrSolverGetOption(solver, "global_precond", value, sizeof(value));
   const int   num_main = strcmp(value, "BJ") ? (int)PETSC_STATIC_ARRAY_LENGTH(main_options) : 2;
   const bool  detail = format == PETSC_VIEWER_ASCII_INFO_DETAIL;
   for(int i = 0 ; i < (detail ? PargemslrOptionGetCount() : num_main) ; i ++)
   {
      const char *name = detail ? NULL : main_options[i];
      if(detail)
      {
         PargemslrOptionGetDescription(i, &name, NULL, NULL);
      }
      PargemslrSolverGetOption(solver, name, value, sizeof(value));
      PetscCall(PetscViewerASCIIPrintf(viewer, "  %s: %s\n", name, value));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode PCCreate_ParGeMSLR(PC pc)
{
   PC_ParGeMSLR       *data;
   PargemslrScalarType type;

   PetscFunctionBegin;
#if defined(PETSC_USE_COMPLEX)
   type = sizeof(PetscReal) == sizeof(double) ? PARGEMSLR_C_COMPLEX_DOUBLE : PARGEMSLR_C_COMPLEX_FLOAT;
#else
   type = sizeof(PetscReal) == sizeof(double) ? PARGEMSLR_C_DOUBLE : PARGEMSLR_C_FLOAT;
#endif
   PetscCall(PetscNew(&data));
   pc->data = data;
   PetscCheck(!PargemslrSolverCreate(type, &data->solver), PETSC_COMM_SELF, PETSC_ERR_MEM, "Cannot create the ParGeMSLR solver");

   pc->ops->setup          = PCSetUp_ParGeMSLR;
   pc->ops->apply          = PCApply_ParGeMSLR;
   pc->ops->reset          = PCReset_ParGeMSLR;
   pc->ops->destroy        = PCDestroy_ParGeMSLR;
   pc->ops->setfromoptions = PCSetFromOptions_ParGeMSLR;
   pc->ops->view           = PCView_ParGeMSLR;
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCParGeMSLRSetOption_C", PCParGeMSLRSetOption_ParGeMSLR));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCParGeMSLRSetOptionsFromFile_C", PCParGeMSLRSetOptionsFromFile_ParGeMSLR));
   PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode PCParGeMSLRRegister(void)
{
   PetscFunctionBegin;
   PetscCall(PCRegister(PCPARGEMSLR, PCCreate_ParGeMSLR));
   PetscFunctionReturn(PETSC_SUCCESS);
}

/* called by PETSc when it loads libpargemslr_petsc with -dll_append */
PETSC_EXTERN PetscErrorCode PetscDLLibraryRegister_pargemslr_petsc(void)
{
   PetscFunctionBegin;
   PetscCall(PCParGeMSLRRegister());
   PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOption(PC pc, const char name[], const char value[])
{
   PetscFunctionBegin;
   PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
   PetscAssertPointer(name, 2);
   PetscAssertPointer(value, 3);
   PetscTryMethod(pc, "PCParGeMSLRSetOption_C", (PC, const char[], const char[]), (pc, name, value));
   PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOptionsFromFile(PC pc, const char filename[])
{
   PetscFunctionBegin;
   PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
   PetscAssertPointer(filename, 2);
   PetscTryMethod(pc, "PCParGeMSLRSetOptionsFromFile_C", (PC, const char[]), (pc, filename));
   PetscFunctionReturn(PETSC_SUCCESS);
}
