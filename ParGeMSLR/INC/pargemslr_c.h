#ifndef PARGEMSLR_C_H
#define PARGEMSLR_C_H

/**
 * @file pargemslr_c.h
 * @brief C interface of the parallel GeMSLR preconditioner.
 * @details Shared by the hypre, MFEM and PETSc interfaces. It includes no other ParGeMSLR header.
 *
 *          All functions return PARGEMSLR_C_SUCCESS or an error code. Setup, Apply and Destroy are collective
 *          on the communicator of the matrix, and Setup returns the same code on every rank. The other
 *          functions are local; set the same options on all ranks.
 */

#include <mpi.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PargemslrSolverStruct *PargemslrSolver;

typedef enum
{
   PARGEMSLR_C_SUCCESS       = 0,
   PARGEMSLR_C_ERR_ARGUMENT  = 1,  /* invalid argument */
   PARGEMSLR_C_ERR_OPTION    = 2,  /* unknown option or invalid value */
   PARGEMSLR_C_ERR_FILE      = 3,  /* cannot read the option file */
   PARGEMSLR_C_ERR_MATRIX    = 4,  /* invalid matrix */
   PARGEMSLR_C_ERR_ORDER     = 5,  /* apply before a successful setup */
   PARGEMSLR_C_ERR_SETUP     = 6,  /* the setup phase failed */
   PARGEMSLR_C_ERR_NUMERICAL = 7,  /* the preconditioner has Inf or NaN */
   PARGEMSLR_C_ERR_MEMORY    = 8   /* out of memory */
} PargemslrErrorCode;

typedef enum
{
   PARGEMSLR_C_FLOAT          = 0,
   PARGEMSLR_C_DOUBLE         = 1,
   PARGEMSLR_C_COMPLEX_FLOAT  = 2, /* (real, imaginary) pairs */
   PARGEMSLR_C_COMPLEX_DOUBLE = 3
} PargemslrScalarType;

typedef enum
{
   PARGEMSLR_C_HOST    = 0,
   PARGEMSLR_C_DEVICE  = 1,
   PARGEMSLR_C_UNIFIED = 2
} PargemslrLocation;

/* Local rows of a square matrix whose rows and columns have the same partition.
 * diag holds the columns [row_start, row_start + nrow_local) with local indices.
 * offd holds the others: column j is the global column offd_map[j].
 * All indices are 0-based. Columns in a row can have any order, without duplicates. */
typedef struct
{
   MPI_Comm    comm;
   long int    nrow_global;
   long int    row_start;
   int         nrow_local;
   const int  *diag_i;
   const int  *diag_j;
   const void *diag_a;
   int         ncol_offd;
   const int  *offd_i;
   const int  *offd_j;
   const void *offd_a;
   const long int *offd_map;   /* always on the host */
   PargemslrLocation location; /* of the other arrays */
} PargemslrMatrix;

typedef struct
{
   long int nnz_matrix;   /* nonzeros of the matrix */
   long int nnz_ilu;      /* nonzeros of the ILU factors */
   long int nnz_lowrank;  /* nonzeros of the low-rank correction */
} PargemslrInfo;

/* Optional. Set the number of OpenMP and BLAS threads of the process, and select a GPU in CUDA builds. */
int PargemslrLibraryInit(MPI_Comm comm, int nthreads);
int PargemslrLibraryFinalize(void);

/* Create a solver with the library's default options and no output, except for warnings of the library. */
int PargemslrSolverCreate(PargemslrScalarType type, PargemslrSolver *solver);

/* Free the solver, call before MPI_Finalize. *solver is set to NULL. */
int PargemslrSolverDestroy(PargemslrSolver *solver);

/* Set an option by name, case insensitive. Used by the next setup. */
int PargemslrSolverSetOption(PargemslrSolver solver, const char *name, const char *value);

/* Current value of an option as a string. */
int PargemslrSolverGetOption(PargemslrSolver solver, const char *name, char *value, size_t length);

/* Read an "inputs" file, in the format of TESTS/parallel or TESTS/hypre.
 * On error no option is changed. */
int PargemslrSolverSetOptionsFromFile(PargemslrSolver solver, const char *filename);

/* Build the preconditioner. The matrix is copied. Can be called again with another matrix. */
int PargemslrSolverSetup(PargemslrSolver solver, const PargemslrMatrix *matrix);

/* Free the preconditioner and keep the options. Collective. */
int PargemslrSolverReset(PargemslrSolver solver);

/* x = M^{-1} b. b and x are the local parts, at the location of the matrix. */
int PargemslrSolverApply(PargemslrSolver solver, const void *b, void *x, PargemslrLocation location);

/* Global size information of the last setup. */
int PargemslrSolverGetInfo(PargemslrSolver solver, PargemslrInfo *info);

/* Description of the last error, valid until the next call with this solver. */
const char* PargemslrSolverGetErrorMessage(PargemslrSolver solver);

/* The options: name, accepted values and help text of option 0, ..., count - 1. */
int PargemslrOptionGetCount(void);
int PargemslrOptionGetDescription(int index, const char **name, const char **values, const char **help);

#ifdef __cplusplus
}
#endif

#endif
