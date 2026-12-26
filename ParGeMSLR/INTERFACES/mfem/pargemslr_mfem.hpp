#ifndef PARGEMSLR_MFEM_H
#define PARGEMSLR_MFEM_H

/**
 * @file pargemslr_mfem.hpp
 * @brief GeMSLR as an MFEM preconditioner for HypreParMatrix.
 * @details Header only, link with the hypre interface. As an mfem::HypreSolver it works with the MFEM
 *          Krylov solvers and with those of hypre, for example mfem::FGMRESSolver and mfem::HypreFGMRES.
 *          With the inner iteration (the default of the GEMSLR and ESCHUR options) the preconditioner
 *          changes from one iteration to the next and needs one of these flexible solvers.
 */

#include "mfem.hpp"
#include "HYPRE_pargemslr.h"
#include <type_traits>

#ifndef MFEM_USE_MPI
#error "The ParGeMSLR interface needs an MPI build of MFEM"
#endif

namespace pargemslr
{
   class MfemPreconditioner : public mfem::HypreSolver
   {
   public:

      /** Default options and no output. Set the matrix with SetOperator. */
      MfemPreconditioner() { this->Create(); }

      explicit MfemPreconditioner(const mfem::HypreParMatrix &A_) : mfem::HypreSolver(&A_) { this->Create(); }

      /** Set an option, for example ("ilu_droptol", "1e-3"). pargemslr_c.h lists the options. */
      void SetOption(const char *name, const char *value)
      {
         HYPRE_ClearAllErrors();
         this->Check(HYPRE_GEMSLRSetOption(this->_solver, name, value));
         this->setup_called = 0;
      }

      void SetOption(const char *name, double value)
      {
         char buffer[64];
         snprintf(buffer, sizeof(buffer), "%.17g", value);
         this->SetOption(name, buffer);
      }

      // A literal 0 can also convert to const char*.
      template<typename T>
      typename std::enable_if<std::is_integral<T>::value>::type
      SetOption(const char *name, T value)
      {
         this->SetOption(name, static_cast<double>(value));
      }

      /** Set the options in a file, in the format of TESTS/parallel/inputs. */
      void SetOptionsFromFile(const char *filename)
      {
         HYPRE_ClearAllErrors();
         this->Check(HYPRE_GEMSLRSetOptionsFromFile(this->_solver, filename));
         this->setup_called = 0;
      }

      /** op must be a HypreParMatrix. The next Mult builds the preconditioner with the same options. */
      void SetOperator(const mfem::Operator &op) override
      {
         const mfem::HypreParMatrix *new_A = dynamic_cast<const mfem::HypreParMatrix*>(&op);
         MFEM_VERIFY(new_A, "The operator must be a HypreParMatrix");
         this->height = new_A->Height();
         this->width = new_A->Width();
         this->A = new_A;
         this->setup_called = 0;
         delete this->X;
         delete this->B;
         this->X = this->B = NULL;
         this->auxB.Delete();
         this->auxB.Reset();
         this->auxX.Delete();
         this->auxX.Reset();
      }

      /** Nonzeros of the preconditioner over those of the matrix, after the setup. */
      double GetFill() const
      {
         HYPRE_Real nnz_ilu = 0, nnz_lowrank = 0;
         HYPRE_ClearAllErrors();
         this->Check(HYPRE_GEMSLRGetNumNonzeros(this->_solver, &nnz_ilu, &nnz_lowrank));
         return (double)(nnz_ilu + nnz_lowrank) / (double)this->A->NNZ();
      }

      operator HYPRE_Solver() const override { return this->_solver; }
      HYPRE_PtrToParSolverFcn SetupFcn() const override { return (HYPRE_PtrToParSolverFcn) HYPRE_GEMSLRSetup; }
      HYPRE_PtrToParSolverFcn SolveFcn() const override { return (HYPRE_PtrToParSolverFcn) HYPRE_GEMSLRSolve; }

      ~MfemPreconditioner() override { HYPRE_GEMSLRDestroy(this->_solver); }

      MfemPreconditioner(const MfemPreconditioner&) = delete;
      MfemPreconditioner& operator=(const MfemPreconditioner&) = delete;

   private:

      void Create()
      {
         HYPRE_ClearAllErrors();
         this->Check(HYPRE_GEMSLRCreateDefault(&this->_solver));
      }

      /* Follows the error mode of the base class. The caller clears the hypre error flag first: it can still have
       * the error of another solver, for example one that did not converge. */
      void Check(HYPRE_Int err) const
      {
         HYPRE_ClearAllErrors();
         if(this->error_mode == ABORT_HYPRE_ERRORS)
         {
            MFEM_VERIFY(!err, "ParGeMSLR: " << HYPRE_GEMSLRGetErrorMessage(this->_solver));
         }
         else if(err && this->error_mode == WARN_HYPRE_ERRORS)
         {
            MFEM_WARNING("ParGeMSLR: " << HYPRE_GEMSLRGetErrorMessage(this->_solver));
         }
      }

      HYPRE_Solver _solver = NULL;
   };
}

#endif
