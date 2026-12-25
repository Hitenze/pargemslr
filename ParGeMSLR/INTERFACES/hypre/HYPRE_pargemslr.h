#ifndef HYPRE_PARGEMSLR_HEADER
#define HYPRE_PARGEMSLR_HEADER

/**
 * @file HYPRE_pargemslr.h
 * @brief GeMSLR as a hypre ParCSR preconditioner.
 * @details The setup and solve functions have the hypre signature, use them with the flexible hypre solvers,
 *          for example HYPRE_ParCSRFlexGMRESSetPrecond. Errors go to the hypre error handler.
 */

#include "HYPRE.h"
#include "HYPRE_utilities.h"
#include "HYPRE_parcsr_mv.h"
#include "HYPRE_parcsr_ls.h"

#ifdef __cplusplus
extern "C"
{
#endif
   /* Optional. Set the number of threads of ParGeMSLR and its BLAS to that of hypre, and select the GPU. */
   HYPRE_Int
   HYPRE_InitGemslr( void );

   HYPRE_Int
   HYPRE_FinalizeGemslr( void );

   /* Solver with the default options and no output. */
   HYPRE_Int
   HYPRE_GEMSLRCreateDefault( HYPRE_Solver *solver );

   /* Solver with the options in the file ./inputs, or the default options if there is no such file. */
   HYPRE_Int
   HYPRE_GEMSLRCreate( HYPRE_Solver *solver );

   /* Solver with the options in a file, see TESTS/hypre/inputs. NULL: same as HYPRE_GEMSLRCreate. */
   HYPRE_Int
   HYPRE_GEMSLRCreateFromFile( HYPRE_Solver *solver, const char *filename );

   HYPRE_Int
   HYPRE_GEMSLRDestroy( HYPRE_Solver solver );

   /* Set an option before the setup, for example ("ilu_droptol", "1e-3"). pargemslr_c.h lists the options. */
   HYPRE_Int
   HYPRE_GEMSLRSetOption( HYPRE_Solver solver, const char *name, const char *value );

   HYPRE_Int
   HYPRE_GEMSLRSetOptionsFromFile( HYPRE_Solver solver, const char *filename );

   HYPRE_Int
   HYPRE_GEMSLRSetup( HYPRE_Solver solver,
                      HYPRE_ParCSRMatrix A,
                      HYPRE_ParVector b,
                      HYPRE_ParVector x );
   HYPRE_Int
   HYPRE_GEMSLRSolve( HYPRE_Solver solver,
                      HYPRE_ParCSRMatrix A,
                      HYPRE_ParVector b,
                      HYPRE_ParVector x );

   /* Description of the last error, hypre itself prints it only if built with HYPRE_ENABLE_PRINT_ERRORS. */
   const char*
   HYPRE_GEMSLRGetErrorMessage( HYPRE_Solver solver );

   /* Global nonzeros of the ILU factors and of the low-rank correction. */
   HYPRE_Int
   HYPRE_GEMSLRGetNumNonzeros( HYPRE_Solver solver, HYPRE_Real *nnz_ilu, HYPRE_Real *nnz_lowrank );
#ifdef __cplusplus
}
#endif

#endif
