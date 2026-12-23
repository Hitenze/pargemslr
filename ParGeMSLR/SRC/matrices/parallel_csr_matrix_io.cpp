
#include "../utils/memory.hpp"
#include "../utils/parallel.hpp"
#include "../utils/utils.hpp"
#include "../utils/protos.hpp"
#include "../vectors/int_vector.hpp"
#include "../vectors/sequential_vector.hpp"
#include "../vectors/parallel_vector.hpp"
#include "matrix.hpp"
#include "csr_matrix.hpp"
#include "parallel_csr_matrix.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <vector>

namespace pargemslr
{
   
   /* check starts[0..np]: from idxin, not decreasing, every part fits in int */
   static const char* CheckPartition( const long int *starts, int np, int idxin)
   {
      if(starts == NULL || starts[0] != idxin)
      {
         return "the partition does not start with the index base";
      }
      for(int i = 0 ; i < np ; i ++)
      {
         if(starts[i+1] < starts[i])
         {
            return "the partition is not in ascending order";
         }
         if(starts[i+1] - starts[i] >= INT_MAX)
         {
            return "too many rows or columns on one MPI rank";
         }
      }
      return NULL;
   }
   
   /* check the local rows, all indices in the base idxin, the row pointer starts from 0 or idxin */
   static const char* CheckLocalCsr( int nrows, long int ncol_global, int idxin, const long int *A_i, const long int *A_j, const void *A_data)
   {
      if(nrows == 0)
      {
         return NULL;
      }
      if(A_i == NULL || (A_i[0] != 0 && A_i[0] != idxin))
      {
         return "the row pointer does not start with 0 or the index base";
      }
      for(int i = 0 ; i < nrows ; i ++)
      {
         if(A_i[i+1] < A_i[i])
         {
            return "the row pointer is not in ascending order";
         }
      }
      long int nnz = A_i[nrows] - A_i[0];
      if(nnz > INT_MAX)
      {
         return "too many nonzeros on one MPI rank";
      }
      if(nnz > 0 && (A_j == NULL || A_data == NULL))
      {
         return "no column indices or values";
      }
      for(long int j = 0 ; j < nnz ; j ++)
      {
         if(A_j[j] < idxin || A_j[j] - idxin >= ncol_global)
         {
            return "column index out of range";
         }
      }
      return NULL;
   }
   
   template <typename T>
   int ParallelCsrMatrixClass<T>::ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const T *dist_data, parallel_log &parlog)
   {
      return this->ReadFromDistributedCSR( row_starts, row_starts, idxin, dist_i, dist_j, dist_data, parlog);
   }
   template int ParallelCsrMatrixClass<float>::ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const float *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<double>::ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const double *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexs>::ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const complexs *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexd>::ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const complexd *dist_data, parallel_log &parlog);
   
   template <typename T>
   int ParallelCsrMatrixClass<T>::ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const T *dist_data, parallel_log &parlog)
   {
      int         i, err = PARGEMSLR_SUCCESS, global_err = PARGEMSLR_SUCCESS;
      int         nrows = 0, ncols, nnz_diag = 0, nnz_offd = 0;
      long int    j, col, row_start, col_start, col_end, shift;
      const char  *message;
      
      MPI_Comm comm;
      int np, myid;
      parlog.GetMpiInfo(np, myid, comm);
      
      /* return the same error on all ranks, the matrix is only modified after this */
      message = (idxin == 0 || idxin == 1) ? CheckPartition( row_starts, np, idxin) : "the index base is not 0 or 1";
      if(message == NULL)
      {
         message = CheckPartition( col_starts, np, idxin);
      }
      if(message == NULL)
      {
         nrows = (int)(row_starts[myid+1] - row_starts[myid]);
         message = CheckLocalCsr( nrows, col_starts[np] - idxin, idxin, dist_i, dist_j, dist_data);
      }
      if(message != NULL)
      {
         printf("Error: distributed CSR input, %s on MPI rank %d\n", message, myid);
         err = PARGEMSLR_ERROR_INVALED_PARAM;
      }
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Allreduce( &err, &global_err, 1, MPI_INT, MPI_MAX, comm));
      PARGEMSLR_RETURN_ON_ERROR( global_err);
      
      /* the partitions must agree */
      std::vector<long int> starts( row_starts, row_starts + np + 1), starts_min( 2*np+2), starts_max( 2*np+2);
      starts.insert( starts.end(), col_starts, col_starts + np + 1);
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Allreduce( starts.data(), starts_min.data(), 2*np+2, MPI_LONG, MPI_MIN, comm));
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Allreduce( starts.data(), starts_max.data(), 2*np+2, MPI_LONG, MPI_MAX, comm));
      if(starts_min != starts_max)
      {
         if(myid == 0)
         {
            printf("Error: distributed CSR input, the partition is not the same on all MPI ranks\n");
         }
         return PARGEMSLR_ERROR_INVALED_PARAM;
      }
      
      row_start = row_starts[myid] - idxin;
      col_start = col_starts[myid] - idxin;
      col_end   = col_starts[myid+1] - idxin;
      ncols     = (int)(col_end - col_start);
      shift     = nrows > 0 ? dist_i[0] : 0;
      
      /* sorted global columns of the off-diagonal part */
      std::vector<long int> offd_cols;
      for(i = 0 ; i < nrows ; i ++)
      {
         for(j = dist_i[i] - shift ; j < dist_i[i+1] - shift ; j ++)
         {
            col = dist_j[j] - idxin;
            if(col >= col_start && col < col_end)
            {
               nnz_diag ++;
            }
            else
            {
               nnz_offd ++;
               if(offd_cols.empty() || offd_cols.back() != col)
               {
                  offd_cols.push_back(col);
               }
            }
         }
      }
      std::sort( offd_cols.begin(), offd_cols.end());
      offd_cols.erase( std::unique( offd_cols.begin(), offd_cols.end()), offd_cols.end());
      
      /* columns with the same (col - first) >> width are next to each other, start at bucket[(col - first) >> width] */
      const long int noffd = (long int)offd_cols.size(), first = noffd > 0 ? offd_cols.front() : 0;
      int width = 0;
      std::vector<int> bucket;
      if(noffd > 0)
      {
         while((offd_cols.back() - first) >> width >= noffd)
         {
            width ++;
         }
         bucket.resize( ((offd_cols.back() - first) >> width) + 2, 0);
         for(long int offd_col : offd_cols)
         {
            bucket[((offd_col - first) >> width) + 1] ++;
         }
         for(size_t k = 1 ; k < bucket.size() ; k ++)
         {
            bucket[k] += bucket[k-1];
         }
      }
      
      err = this->Setup( nrows, row_start, row_starts[np] - idxin, ncols, col_start, col_starts[np] - idxin, parlog); PARGEMSLR_RETURN_ON_ERROR(err);
      err = this->_offd_map_v.Setup( (int)noffd); PARGEMSLR_RETURN_ON_ERROR(err);
      std::copy( offd_cols.begin(), offd_cols.end(), this->_offd_map_v.GetData());
      err = this->_diag_mat.Setup( nrows, ncols, nnz_diag, kMemoryHost, false); PARGEMSLR_RETURN_ON_ERROR(err);
      err = this->_offd_mat.Setup( nrows, (int)noffd, nnz_offd, kMemoryHost, false); PARGEMSLR_RETURN_ON_ERROR(err);
      
      int *diag_i = this->_diag_mat.GetI(), *diag_j = this->_diag_mat.GetJ();
      int *offd_i = this->_offd_mat.GetI(), *offd_j = this->_offd_mat.GetJ();
      T   *diag_a = this->_diag_mat.GetData(), *offd_a = this->_offd_mat.GetData();
      
      nnz_diag = 0;
      nnz_offd = 0;
      diag_i[0] = 0;
      offd_i[0] = 0;
      for(i = 0 ; i < nrows ; i ++)
      {
         for(j = dist_i[i] - shift ; j < dist_i[i+1] - shift ; j ++)
         {
            col = dist_j[j] - idxin;
            if(col >= col_start && col < col_end)
            {
               diag_j[nnz_diag] = (int)(col - col_start);
               diag_a[nnz_diag++] = dist_data[j];
            }
            else
            {
               const int *range = bucket.data() + ((col - first) >> width);
               offd_j[nnz_offd] = (int)(std::lower_bound( offd_cols.begin() + range[0], offd_cols.begin() + range[1], col) - offd_cols.begin());
               offd_a[nnz_offd++] = dist_data[j];
            }
         }
         diag_i[i+1] = nnz_diag;
         offd_i[i+1] = nnz_offd;
      }
      
      /* a (row, col) pair may be given more than once */
      err = this->_diag_mat.SumDuplicates(); PARGEMSLR_RETURN_ON_ERROR(err);
      err = this->_offd_mat.SumDuplicates(); PARGEMSLR_RETURN_ON_ERROR(err);
      
      return this->SortOffdMap();
   }
   template int ParallelCsrMatrixClass<float>::ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const float *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<double>::ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const double *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexs>::ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const complexs *dist_data, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexd>::ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const complexd *dist_data, parallel_log &parlog);
   
}
