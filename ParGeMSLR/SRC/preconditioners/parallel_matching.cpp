/**
 * @file parallel_matching.cpp
 * @brief Column matching of a distributed matrix, see parallel_matching.hpp.
 */

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>
#include "../utils/column_matching.hpp"
#include "parallel_matching.hpp"

namespace pargemslr
{
   template <typename T>
   static double EntryAbs( const T &v)
   {
      return std::fabs((double)v);
   }
   
   template <typename T>
   static double EntryAbs( const ComplexValueClass<T> &v)
   {
      return std::hypot((double)v.Real(), (double)v.Imag());
   }
   
   /* v*2^e, exact unless the result overflows or underflows */
   template <typename T>
   static T ScalePower2( const T &v, int e)
   {
      return std::ldexp(v, e);
   }
   
   template <typename T>
   static ComplexValueClass<T> ScalePower2( const ComplexValueClass<T> &v, int e)
   {
      return ComplexValueClass<T>( std::ldexp(v.Real(), e), std::ldexp(v.Imag(), e));
   }
   
   /* square matrix with the row distribution of A, from local rows with global column numbers */
   template <typename T>
   static void BuildParallelCsr( ParallelCsrMatrixClass<T> &A, const std::vector<int> &row_ptr, const std::vector<int> &cols,
                                   const std::vector<T> &vals, ParallelCsrMatrixClass<T> &M)
   {
      const int      n_local = A.GetNumRowsLocal();
      const int      start = (int)A.GetRowStartGlobal();
      const long int n_global = A.GetNumRowsGlobal();
      int            i, k, nnz_diag = 0;
      
      std::vector<int> map;
      for(k = 0; k < row_ptr[n_local]; k++)
      {
         if(cols[k] >= start && cols[k] - start < n_local)
         {
            nnz_diag++;
         }
         else
         {
            map.push_back(cols[k]);
         }
      }
      std::sort( map.begin(), map.end());
      map.erase( std::unique( map.begin(), map.end()), map.end());
      
      M.Setup( n_local, start, n_global, n_local, start, n_global, A);
      
      CsrMatrixClass<T> &diag = M.GetDiagMat();
      CsrMatrixClass<T> &offd = M.GetOffdMat();
      diag.Setup( n_local, n_local, nnz_diag, kMemoryHost, true, false);
      offd.Setup( n_local, (int)map.size(), row_ptr[n_local] - nnz_diag, kMemoryHost, true, false);
      M.GetOffdMap().Setup((int)map.size());
      std::copy( map.begin(), map.end(), M.GetOffdMap().GetData());
      M.IsOffdMapSorted() = true;
      
      int kd = 0, ko = 0;
      diag.GetI()[0] = 0;
      offd.GetI()[0] = 0;
      for(i = 0; i < n_local; i++)
      {
         for(k = row_ptr[i]; k < row_ptr[i+1]; k++)
         {
            if(cols[k] >= start && cols[k] - start < n_local)
            {
               diag.GetJ()[kd] = cols[k] - start;
               diag.GetData()[kd++] = vals[k];
            }
            else
            {
               offd.GetJ()[ko] = (int)(std::lower_bound( map.begin(), map.end(), cols[k]) - map.begin());
               offd.GetData()[ko++] = vals[k];
            }
         }
         diag.GetI()[i+1] = kd;
         offd.GetI()[i+1] = ko;
      }
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelMatchingClass<MatrixType, VectorType, DataType>::Clear()
   {
      this->_option = kMatchingNo;
      this->_active = false;
      this->_inside = false;
      this->_matrix.Clear();
      this->_permutation.Clear();
      this->_row_scale.clear();
      this->_col_scale.clear();
      this->_sol.Clear();
      this->_rhs.Clear();
      
      return PARGEMSLR_SUCCESS;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelMatchingClass<MatrixType, VectorType, DataType>::Setup(MatrixType &A, int print_option)
   {
      typedef DataType T;
      
      const int option = this->_option;
      this->Clear();
      this->_option = option;
      
      if(option != kMatchingPermute && option != kMatchingScale)
      {
         return PARGEMSLR_SUCCESS;
      }
      
#ifdef PARGEMSLR_CUDA
      PARGEMSLR_WARNING("Column matching is not supported in CUDA builds, not used.");
      return PARGEMSLR_SUCCESS;
#endif
      
      int      np, myid;
      MPI_Comm comm;
      A.GetMpiInfo(np, myid, comm);
      
      const bool  scale = option == kMatchingScale;
      const int   n_local = A.GetNumRowsLocal();
      int         i, j, k;
      
      CsrMatrixClass<T> &diag = A.GetDiagMat();
      CsrMatrixClass<T> &offd = A.GetOffdMat();
      const int   *D_i = diag.GetI(), *D_j = diag.GetJ();
      const int   *O_i = offd.GetNumRowsLocal() == n_local ? offd.GetI() : NULL, *O_j = offd.GetJ();
      const int   nnz_diag = n_local > 0 ? D_i[n_local] : 0;
      const int   nnz_offd = n_local > 0 && O_i ? O_i[n_local] : 0;
      
      /* the matching uses int for the whole matrix, and needs the same distribution of rows and columns */
      long int nnz_local = (long int)nnz_diag + nnz_offd, nnz_global;
      int      supported = A.GetNumRowsGlobal() == A.GetNumColsGlobal() && A.GetNumRowsGlobal() < INT_MAX &&
                           A.GetRowStartGlobal() == A.GetColStartGlobal() && n_local == A.GetNumColsLocal(), all_supported;
      PARGEMSLR_MPI_CALL( PargemslrMpiAllreduce( &nnz_local, &nnz_global, 1, MPI_SUM, comm) );
      PARGEMSLR_MPI_CALL( PargemslrMpiAllreduce( &supported, &all_supported, 1, MPI_MIN, comm) );
      if(!all_supported || nnz_global >= INT_MAX)
      {
         if(myid == 0)
         {
            PARGEMSLR_WARNING("Column matching needs a square matrix with less than 2^31 entries, not used.");
         }
         return PARGEMSLR_SUCCESS;
      }
      const int n = (int)A.GetNumRowsGlobal();
      const int start = (int)A.GetRowStartGlobal();
      if(n == 0)
      {
         return PARGEMSLR_SUCCESS;
      }
      
      /* local rows with global column numbers, the diagonal shift goes to the diagonal of A and not of M */
      T diag_shift;
      A.GetComplexShift(diag_shift);
      const bool shifted = !(diag_shift == T());
      
      std::vector<int>  row_ptr(n_local + 1, 0), cols(nnz_local);
      std::vector<T>    vals(nnz_local);
      int nnz = 0;
      for(i = 0; i < n_local; i++)
      {
         bool add = shifted;
         for(k = D_i[i]; k < D_i[i+1]; k++)
         {
            cols[nnz] = start + D_j[k];
            vals[nnz] = diag.GetData()[k];
            if(add && D_j[k] == i)
            {
               vals[nnz] += diag_shift;
               add = false;
            }
            nnz++;
         }
         if(nnz_offd > 0)
         {
            for(k = O_i[i]; k < O_i[i+1]; k++)
            {
               cols[nnz] = (int)A.GetOffdMap()[O_j[k]];
               vals[nnz] = offd.GetData()[k];
               nnz++;
            }
         }
         row_ptr[i+1] = nnz;
      }
      
      /* the matching itself runs on rank 0 */
      std::vector<int>     lens(n_local + 1, 0), n_locals(np), starts(np), nnzs(np), nnz_starts(np), all_ptr, all_cols;
      std::vector<double>  abs_vals(nnz_local), all_abs;
      for(i = 0; i < n_local; i++)
      {
         lens[i] = row_ptr[i+1] - row_ptr[i];
      }
      for(k = 0; k < nnz; k++)
      {
         abs_vals[k] = EntryAbs(vals[k]);
      }
      PARGEMSLR_MPI_CALL( MPI_Gather( &n_local, 1, MPI_INT, n_locals.data(), 1, MPI_INT, 0, comm) );
      PARGEMSLR_MPI_CALL( MPI_Gather( &nnz, 1, MPI_INT, nnzs.data(), 1, MPI_INT, 0, comm) );
      if(myid == 0)
      {
         for(i = 1; i < np; i++)
         {
            starts[i] = starts[i-1] + n_locals[i-1];
            nnz_starts[i] = nnz_starts[i-1] + nnzs[i-1];
         }
         all_ptr.resize( n + 1);
         all_cols.resize( nnz_global + 1);
         all_abs.resize( nnz_global + 1);
      }
      /* the row lengths go one place to the right, to be summed up */
      PARGEMSLR_MPI_CALL( MPI_Gatherv( lens.data(), n_local, MPI_INT, myid == 0 ? all_ptr.data() + 1 : NULL, n_locals.data(), starts.data(), MPI_INT, 0, comm) );
      PARGEMSLR_MPI_CALL( MPI_Gatherv( cols.data(), nnz, MPI_INT, all_cols.data(), nnzs.data(), nnz_starts.data(), MPI_INT, 0, comm) );
      PARGEMSLR_MPI_CALL( MPI_Gatherv( abs_vals.data(), nnz, MPI_DOUBLE, all_abs.data(), nnzs.data(), nnz_starts.data(), MPI_DOUBLE, 0, comm) );
      
      std::vector<int> qperm(n), row_scale(scale ? n : 0), col_scale(scale ? n : 0);
      int nmoved = 0;
      if(myid == 0)
      {
         all_ptr[0] = 0;
         for(i = 0; i < n; i++)
         {
            all_ptr[i+1] += all_ptr[i];
         }
         int nmatched = MaxProductMatchingHost( n, all_ptr.data(), all_cols.data(), all_abs.data(), qperm, scale ? &row_scale : NULL,
                                                scale ? &col_scale : NULL);
         for(i = 0; i < n; i++)
         {
            nmoved += qperm[i] != i;
         }
         if(print_option > 0)
         {
            PARGEMSLR_PRINT("Column matching: %d of %d rows matched, %d columns moved\n", nmatched, n, nmoved);
         }
      }
      PARGEMSLR_MPI_CALL( PargemslrMpiBcast( &nmoved, 1, 0, comm) );
      if(nmoved == 0 && !scale)
      {
         return PARGEMSLR_SUCCESS;
      }
      PARGEMSLR_MPI_CALL( PargemslrMpiBcast( qperm.data(), n, 0, comm) );
      if(scale)
      {
         PARGEMSLR_MPI_CALL( PargemslrMpiBcast( row_scale.data(), n, 0, comm) );
         PARGEMSLR_MPI_CALL( PargemslrMpiBcast( col_scale.data(), n, 0, comm) );
      }
      
      /* column j of A is column rqperm[j] of M */
      std::vector<int> rqperm(n);
      for(i = 0; i < n; i++)
      {
         rqperm[qperm[i]] = i;
      }
      
      for(i = 0; i < n_local; i++)
      {
         for(k = row_ptr[i]; k < row_ptr[i+1]; k++)
         {
            j = cols[k];
            cols[k] = rqperm[j];
            if(scale)
            {
               vals[k] = ScalePower2( vals[k], row_scale[start+i] + col_scale[j]);
            }
         }
      }
      BuildParallelCsr( A, row_ptr, cols, vals, this->_matrix);
      if(nmoved == 0)
      {
         this->_matrix.GetSeparatorNumSubdomains() = A.GetSeparatorNumSubdomains();
         this->_matrix.GetSeparatorDomi() = A.GetSeparatorDomi();
      }
      
      std::vector<int>  one_ptr(n_local + 1), one_cols(n_local);
      std::vector<T>    ones(n_local, T(1.0));
      for(i = 0; i < n_local; i++)
      {
         one_ptr[i] = i;
         one_cols[i] = rqperm[start+i];
      }
      one_ptr[n_local] = n_local;
      BuildParallelCsr( A, one_ptr, one_cols, ones, this->_permutation);
      
      this->_sol.Setup( n_local, start, n, kMemoryHost, true, A);
      if(scale)
      {
         this->_rhs.Setup( n_local, start, n, kMemoryHost, true, A);
         this->_row_scale.assign( row_scale.begin() + start, row_scale.begin() + start + n_local);
         this->_col_scale.assign( col_scale.begin() + start, col_scale.begin() + start + n_local);
      }
      this->_active = true;
      
      return PARGEMSLR_SUCCESS;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   VectorType& ParallelMatchingClass<MatrixType, VectorType, DataType>::BeginSolve(VectorType &rhs)
   {
      this->_sol.Fill(DataType());
      
      if(this->_option != kMatchingScale)
      {
         return rhs;
      }
      for(size_t i = 0; i < this->_row_scale.size(); i++)
      {
         this->_rhs.GetData()[i] = ScalePower2( rhs.GetData()[i], this->_row_scale[i]);
      }
      return this->_rhs;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelMatchingClass<MatrixType, VectorType, DataType>::EndSolve(VectorType &x)
   {
      DataType one = 1.0, zero = 0.0;
      int err = this->_permutation.MatVec( 'N', one, this->_sol, zero, x);
      for(size_t i = 0; i < this->_col_scale.size(); i++)
      {
         x.GetData()[i] = ScalePower2( x.GetData()[i], this->_col_scale[i]);
      }
      return err;
   }
   
   template class ParallelMatchingClass<ParallelCsrMatrixClass<float>, ParallelVectorClass<float>, float>;
   template class ParallelMatchingClass<ParallelCsrMatrixClass<double>, ParallelVectorClass<double>, double>;
   template class ParallelMatchingClass<ParallelCsrMatrixClass<complexs>, ParallelVectorClass<complexs>, complexs>;
   template class ParallelMatchingClass<ParallelCsrMatrixClass<complexd>, ParallelVectorClass<complexd>, complexd>;
}
