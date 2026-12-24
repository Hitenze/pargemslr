/**
 * @file ilu_multi_rhs.cpp
 * @brief ILU solve with several right-hand sides at once.
 */

#include <vector>
#include "../utils/memory.hpp"
#include "../utils/parallel.hpp"
#include "../utils/utils.hpp"
#include "../vectors/vector.hpp"
#include "../vectors/sequential_vector.hpp"
#include "../matrices/csr_matrix.hpp"
#include "ilu.hpp"

/* number of right-hand sides solved together */
#define PARGEMSLR_ILU_MULTI_RHS_WIDTH 8

namespace pargemslr
{
   /* Solve L(D^{-1}+U)w = w, w holds NB right-hand sides by rows (w[i*NB+r]). Each right-hand side sees
    * the same operations in the same order as in IluClass::SolveHost, so the results are identical. */
   template <int NB, typename T>
   static void IluSolveInterleavedHost( int n, const int *L_i, const int *L_j, const T *L_a, const T *D,
                                          const int *U_i, const int *U_j, const T *U_a, T *w)
   {
      int   i, j, r;
      T     t[NB];
      
      for( i = 0; i < n; i++ )
      {
         T *wi = w + (size_t)i*NB;
         for( r = 0; r < NB; r++ )
         {
            t[r] = wi[r];
         }
         for( j = L_i[i]; j < L_i[i+1]; j++ )
         {
            const T  a = L_a[j];
            const T *wj = w + (size_t)L_j[j]*NB;
            for( r = 0; r < NB; r++ )
            {
               t[r] -= a * wj[r];
            }
         }
         for( r = 0; r < NB; r++ )
         {
            wi[r] = t[r];
         }
      }
      
      for( i = n-1; i >= 0; i-- )
      {
         T *wi = w + (size_t)i*NB;
         const T d = D[i];
         for( r = 0; r < NB; r++ )
         {
            t[r] = wi[r];
         }
         for( j = U_i[i]; j < U_i[i+1]; j++ )
         {
            const T  a = U_a[j];
            const T *wj = w + (size_t)U_j[j]*NB;
            for( r = 0; r < NB; r++ )
            {
               t[r] -= a * wj[r];
            }
         }
         for( r = 0; r < NB; r++ )
         {
            wi[r] = t[r] * d;
         }
      }
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int IluClass<MatrixType, VectorType, DataType>::SolveMultiRhs( int nrhs, DataType *x, int ldx, DataType *rhs, int ldrhs)
   {
      const int NB = PARGEMSLR_ILU_MULTI_RHS_WIDTH;
      const int n = this->_n;
      int       i, k, r;
      
      PARGEMSLR_CHKERR(nrhs < 0 || ldx < n || ldrhs < n);
      
      if(!(this->_ready))
      {
         PARGEMSLR_ERROR("Solve without setup.");
         return PARGEMSLR_ERROR_FUNCTION_CALL_ERR;
      }
      
      if(n == 0 || nrhs == 0)
      {
         return PARGEMSLR_SUCCESS;
      }
      
      bool blocked = this->_location == kMemoryHost &&
                     (this->_option == kIluOptionILUT || this->_option == kIluOptionILUK);
#ifdef PARGEMSLR_OPENMP
      /* level scheduling and the polynomial solve store the factors in another order */
      if(this->_omp_option != kIluOpenMPNo && PargemslrGetOpenmpGlobalMaxNumThreads() > 1)
      {
         blocked = false;
      }
#endif
      
      k = 0;
      if(blocked)
      {
         const int      *L_i = this->_L.GetI(), *L_j = this->_L.GetJ();
         const int      *U_i = this->_U.GetI(), *U_j = this->_U.GetJ();
         const DataType *L_a = this->_L.GetData(), *U_a = this->_U.GetData(), *D = this->_D.GetData();
         const int      *p = this->_row_perm_vec.GetLengthLocal() > 0 ? this->_row_perm_vec.GetData() : NULL;
         const int      *q = (p != NULL && this->_col_perm_vec.GetLengthLocal() > 0) ? this->_col_perm_vec.GetData() : p;
         
         std::vector<DataType> w;
         if(nrhs > 1)
         {
            w.resize((size_t)n*NB);
         }
         
         /* pad the last group, one full-width solve costs less than two single ones */
         for( ; k < nrhs && nrhs - k > 1; k += NB)
         {
            const int nk = PargemslrMin(NB, nrhs - k);
            for( i = 0; i < n; i++ )
            {
               const DataType *b = rhs + (size_t)k*ldrhs + (p ? p[i] : i);
               DataType *wi = w.data() + (size_t)i*NB;
               for( r = 0; r < nk; r++ )
               {
                  wi[r] = b[(size_t)r*ldrhs];
               }
               for( ; r < NB; r++ )
               {
                  wi[r] = DataType();
               }
            }
            
            IluSolveInterleavedHost<NB>( n, L_i, L_j, L_a, D, U_i, U_j, U_a, w.data());
            
            for( i = 0; i < n; i++ )
            {
               DataType *y = x + (size_t)k*ldx + (q ? q[i] : i);
               const DataType *wi = w.data() + (size_t)i*NB;
               for( r = 0; r < nk; r++ )
               {
                  y[(size_t)r*ldx] = wi[r];
               }
            }
         }
      }
      
      /* one by one */
      for( ; k < nrhs; k++)
      {
         VectorType xk, rhsk;
         xk.SetupPtr( x + (size_t)k*ldx, n, this->_location);
         rhsk.SetupPtr( rhs + (size_t)k*ldrhs, n, this->_location);
         int err = this->Solve( xk, rhsk);
         if(err != PARGEMSLR_SUCCESS)
         {
            return err;
         }
      }
      
      return PARGEMSLR_SUCCESS;
   }
   template int precond_ilu_csr_seq_float::SolveMultiRhs( int nrhs, float *x, int ldx, float *rhs, int ldrhs);
   template int precond_ilu_csr_seq_double::SolveMultiRhs( int nrhs, double *x, int ldx, double *rhs, int ldrhs);
   template int precond_ilu_csr_seq_complexs::SolveMultiRhs( int nrhs, complexs *x, int ldx, complexs *rhs, int ldrhs);
   template int precond_ilu_csr_seq_complexd::SolveMultiRhs( int nrhs, complexd *x, int ldx, complexd *rhs, int ldrhs);
}
