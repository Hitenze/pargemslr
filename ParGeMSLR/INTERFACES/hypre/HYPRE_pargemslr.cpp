#include "HYPRE_pargemslr.hpp"
#include "pargemslr_c.h"

#include <climits>
#include <new>
#include <vector>

#if defined(HYPRE_COMPLEX) || defined(HYPRE_LONG_DOUBLE)
#error "The ParGeMSLR hypre interface supports real single and double precision only"
#endif

namespace
{
   struct GemslrData
   {
      hypre_Solver    base;    /* must be the first member, for HYPRE_SolverSetup and hypre_MGR */
      PargemslrSolver solver;
      char            message[1024];
   };

   PargemslrSolver Solver(HYPRE_Solver solver)
   {
      return ((GemslrData*)solver)->solver;
   }

   HYPRE_Int Error(HYPRE_Solver solver, const char *message, HYPRE_Int code = HYPRE_ERROR_GENERIC)
   {
      char *buffer = ((GemslrData*)solver)->message;
      snprintf(buffer, sizeof(((GemslrData*)solver)->message), "%s", message);
      hypre_error_w_msg(code, buffer);
      return hypre_error_flag;
   }

   HYPRE_Int CheckError(HYPRE_Solver solver, int err)
   {
      if(err)
      {
         return Error(solver, PargemslrSolverGetErrorMessage(Solver(solver)),
                      err == PARGEMSLR_C_ERR_MEMORY ? HYPRE_ERROR_MEMORY : HYPRE_ERROR_GENERIC);
      }
      return hypre_error_flag;
   }

   /* -1: not supported */
   int Location(HYPRE_MemoryLocation hypre_location)
   {
      hypre_MemoryLocation actual_location = hypre_GetActualMemLocation(hypre_location);
      if(actual_location == hypre_MEMORY_HOST)
      {
         return PARGEMSLR_C_HOST;
      }
#ifdef PARGEMSLR_CUDA
      if(actual_location == hypre_MEMORY_DEVICE)
      {
         return PARGEMSLR_C_DEVICE;
      }
      if(actual_location == hypre_MEMORY_UNIFIED)
      {
         return PARGEMSLR_C_UNIFIED;
      }
#endif
      return -1;
   }

   /* hypre indices as int, copied if hypre uses 64-bit local indices */
   const int* LocalIndices(const HYPRE_Int *indices, HYPRE_Int length, HYPRE_MemoryLocation location, std::vector<int> &buffer)
   {
      if(sizeof(HYPRE_Int) == sizeof(int) || !indices)
      {
         return (const int*)indices;
      }
      std::vector<HYPRE_Int> host(length);
      hypre_TMemcpy(host.data(), (HYPRE_Int*)indices, HYPRE_Int, length, HYPRE_MEMORY_HOST, location);
      buffer.resize(length + 1);
      for(HYPRE_Int i = 0 ; i < length ; i ++)
      {
         buffer[i] = (int)host[i];
      }
      return buffer.data();
   }
}

extern "C"
{

HYPRE_Int
HYPRE_InitGemslr( void )
{
#ifdef PARGEMSLR_OPENMP
   int nthreads = hypre_NumThreads();
#else
   int nthreads = 1;
#endif
   if(PargemslrLibraryInit(hypre_MPI_COMM_WORLD, nthreads))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "ParGeMSLR: initialization failed");
   }
   return hypre_error_flag;
}

HYPRE_Int
HYPRE_FinalizeGemslr( void )
{
   PargemslrLibraryFinalize();
   return hypre_error_flag;
}

HYPRE_Int
HYPRE_GEMSLRCreateDefault( HYPRE_Solver *solver )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }

   GemslrData *data = hypre_CTAlloc(GemslrData, 1, HYPRE_MEMORY_HOST);
   data->base.setup   = (HYPRE_PtrToSolverFcn) HYPRE_GEMSLRSetup;
   data->base.solve   = (HYPRE_PtrToSolverFcn) HYPRE_GEMSLRSolve;
   data->base.destroy = (HYPRE_PtrToDestroyFcn) HYPRE_GEMSLRDestroy;

   PargemslrScalarType type = sizeof(HYPRE_Complex) == sizeof(double) ? PARGEMSLR_C_DOUBLE : PARGEMSLR_C_FLOAT;
   if(PargemslrSolverCreate(type, &data->solver))
   {
      hypre_TFree(data, HYPRE_MEMORY_HOST);
      *solver = NULL;
      hypre_error_w_msg(HYPRE_ERROR_MEMORY, "ParGeMSLR: cannot create the solver");
      return hypre_error_flag;
   }
   *solver = (HYPRE_Solver)data;
   return hypre_error_flag;
}

HYPRE_Int
HYPRE_GEMSLRCreate( HYPRE_Solver *solver )
{
   return HYPRE_GEMSLRCreateFromFile( solver, NULL );
}

HYPRE_Int
HYPRE_GEMSLRCreateFromFile( HYPRE_Solver *solver, const char *filename )
{
   HYPRE_GEMSLRCreateDefault(solver);
   if(!solver || !*solver)
   {
      return hypre_error_flag;
   }
   PargemslrSolverSetOption(Solver(*solver), "print_level", "1");
   if(filename)
   {
      return HYPRE_GEMSLRSetOptionsFromFile(*solver, filename);
   }
   FILE *file = fopen("inputs", "r");
   if(file)
   {
      fclose(file);
      return HYPRE_GEMSLRSetOptionsFromFile(*solver, "inputs");
   }
   return hypre_error_flag;
}

HYPRE_Int
HYPRE_GEMSLRDestroy( HYPRE_Solver solver )
{
   if(solver)
   {
      GemslrData *data = (GemslrData*)solver;
      PargemslrSolverDestroy(&data->solver);
      hypre_TFree(data, HYPRE_MEMORY_HOST);
   }
   return hypre_error_flag;
}

HYPRE_Int
HYPRE_GEMSLRSetOption( HYPRE_Solver solver, const char *name, const char *value )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   return CheckError(solver, PargemslrSolverSetOption(Solver(solver), name, value));
}

HYPRE_Int
HYPRE_GEMSLRSetOptionsFromFile( HYPRE_Solver solver, const char *filename )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   return CheckError(solver, PargemslrSolverSetOptionsFromFile(Solver(solver), filename));
}

HYPRE_Int
HYPRE_GEMSLRSetup( HYPRE_Solver solver,
                   HYPRE_ParCSRMatrix A,
                   HYPRE_ParVector,
                   HYPRE_ParVector )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   if(!A)
   {
      hypre_error_in_arg(2);
      return hypre_error_flag;
   }

   hypre_CSRMatrix *diag = hypre_ParCSRMatrixDiag(A);
   hypre_CSRMatrix *offd = hypre_ParCSRMatrixOffd(A);

   if(hypre_ParCSRMatrixGlobalNumRows(A) != hypre_ParCSRMatrixGlobalNumCols(A))
   {
      return Error(solver, "the matrix is not square");
   }

   /* these errors can be on some of the ranks only */
   const char *message = NULL;
   int location = Location(hypre_CSRMatrixMemoryLocation(diag));
   HYPRE_Int nrow = hypre_CSRMatrixNumRows(diag);
   HYPRE_Int ncol_offd = hypre_CSRMatrixNumCols(offd);
   HYPRE_Int diag_nnz = hypre_CSRMatrixNumNonzeros(diag);
   HYPRE_Int offd_nnz = hypre_CSRMatrixNumNonzeros(offd);
   if(hypre_CSRMatrixNumCols(diag) != nrow || hypre_ParCSRMatrixFirstColDiag(A) != hypre_ParCSRMatrixFirstRowIndex(A))
   {
      message = "the rows and the columns have different partitions";
   }
   else if(location < 0 || Location(hypre_CSRMatrixMemoryLocation(offd)) != location)
   {
      message = "this memory location is not supported";
   }
   else if(nrow >= INT_MAX || diag_nnz > INT_MAX || offd_nnz > INT_MAX)
   {
      message = "the local matrix is too large for 32-bit indices";
   }
   int failed = message != NULL, failed_global;
   MPI_Allreduce(&failed, &failed_global, 1, MPI_INT, MPI_MAX, hypre_ParCSRMatrixComm(A));
   if(failed_global)
   {
      return Error(solver, message ? message : "the matrix is not supported on another MPI rank");
   }

   int err;
   {
      std::vector<int> diag_i, diag_j, offd_i, offd_j;
      HYPRE_BigInt *map = hypre_ParCSRMatrixColMapOffd(A);
      std::vector<long int> offd_map(map, map + ncol_offd);
      HYPRE_MemoryLocation hypre_location = hypre_CSRMatrixMemoryLocation(diag);

      PargemslrMatrix matrix;
      matrix.comm        = hypre_ParCSRMatrixComm(A);
      matrix.nrow_global = hypre_ParCSRMatrixGlobalNumRows(A);
      matrix.row_start   = hypre_ParCSRMatrixFirstRowIndex(A);
      matrix.nrow_local  = (int)nrow;
      matrix.diag_i      = LocalIndices(hypre_CSRMatrixI(diag), nrow + 1, hypre_location, diag_i);
      matrix.diag_j      = LocalIndices(hypre_CSRMatrixJ(diag), diag_nnz, hypre_location, diag_j);
      matrix.diag_a      = hypre_CSRMatrixData(diag);
      matrix.ncol_offd   = (int)ncol_offd;
      matrix.offd_i      = LocalIndices(hypre_CSRMatrixI(offd), nrow + 1, hypre_location, offd_i);
      matrix.offd_j      = LocalIndices(hypre_CSRMatrixJ(offd), offd_nnz, hypre_location, offd_j);
      matrix.offd_a      = hypre_CSRMatrixData(offd);
      matrix.offd_map    = offd_map.data();
      matrix.location    = (PargemslrLocation)location;
      err = PargemslrSolverSetup(Solver(solver), &matrix);
   }
   return CheckError(solver, err);
}

HYPRE_Int
HYPRE_GEMSLRSolve( HYPRE_Solver solver,
                   HYPRE_ParCSRMatrix,
                   HYPRE_ParVector b,
                   HYPRE_ParVector x )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   if(!b)
   {
      hypre_error_in_arg(3);
      return hypre_error_flag;
   }
   if(!x)
   {
      hypre_error_in_arg(4);
      return hypre_error_flag;
   }
   hypre_Vector *b_local = hypre_ParVectorLocalVector(b);
   hypre_Vector *x_local = hypre_ParVectorLocalVector(x);
   if(hypre_VectorNumVectors(b_local) != 1 || hypre_VectorNumVectors(x_local) != 1)
   {
      return Error(solver, "multivectors are not supported");
   }
   int location = Location(hypre_VectorMemoryLocation(b_local));
   if(location < 0 || Location(hypre_VectorMemoryLocation(x_local)) != location)
   {
      return Error(solver, "b and x are not at the same supported memory location");
   }
   return CheckError(solver, PargemslrSolverApply(Solver(solver), hypre_VectorData(b_local),
                                                          hypre_VectorData(x_local), (PargemslrLocation)location));
}

const char*
HYPRE_GEMSLRGetErrorMessage( HYPRE_Solver solver )
{
   return solver ? ((GemslrData*)solver)->message : "missing solver";
}

HYPRE_Int
HYPRE_GEMSLRGetNumNonzeros( HYPRE_Solver solver, HYPRE_Real *nnz_ilu, HYPRE_Real *nnz_lowrank )
{
   if(!solver)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   PargemslrInfo info;
   int err = PargemslrSolverGetInfo(Solver(solver), &info);
   if(!err)
   {
      if(nnz_ilu)     { *nnz_ilu = (HYPRE_Real)info.nnz_ilu; }
      if(nnz_lowrank) { *nnz_lowrank = (HYPRE_Real)info.nnz_lowrank; }
   }
   return CheckError(solver, err);
}

}
