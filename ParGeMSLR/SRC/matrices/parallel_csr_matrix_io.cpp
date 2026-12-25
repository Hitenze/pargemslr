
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
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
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
   
   /* read a text file line by line from a given position */
   class LineReaderClass
   {
   private:
      
      static const size_t  _capacity = 1 << 22;
      FILE                 *_f;
      std::vector<char>    _buffer;
      size_t               _begin, _end;
      long int             _pos, _stop;
      bool                 _eof;
      
   public:
      
      /* the next line starts at _pos, lines that start before stop are needed */
      LineReaderClass( FILE *f, long int pos, long int stop) : _f(f), _buffer(_capacity + 1), _begin(0), _end(0), _pos(pos), _stop(stop), _eof(false)
      {
         _eof = fseeko( f, (off_t)pos, SEEK_SET) != 0;
      }
      
      long int GetPosition() const
      {
         return this->_pos;
      }
      
      /* next line, the newline is replaced by a null character. Return 1 when there is a line, 0 at the end, -1 if the line is too long */
      int Next( char *&line, size_t &length)
      {
         while(true)
         {
            line = this->_buffer.data() + this->_begin;
            length = this->_end - this->_begin;
            char *newline = (char*) memchr( line, '\n', length);
            if(newline == NULL && !this->_eof)
            {
               if(length == _capacity)
               {
                  return -1;
               }
               memmove( this->_buffer.data(), line, length);
               this->_begin = 0;
               this->_end = length;
               long int wanted = PargemslrMax( this->_stop - this->_pos - (long int)length, 65536L);
               size_t count = fread( this->_buffer.data() + length, 1, PargemslrMin( (long int)(_capacity - length), wanted), this->_f);
               this->_end += count;
               this->_eof = count == 0;
               continue;
            }
            if(newline == NULL && length == 0)
            {
               return 0;
            }
            size_t used = length;
            if(newline != NULL)
            {
               length = newline - line;
               used = length + 1;
            }
            line[length] = '\0';
            this->_begin += used;
            this->_pos += used;
            return 1;
         }
      }
   };
   
   static inline bool IsBlank( char c)
   {
      return c == ' ' || (c >= '\t' && c <= '\r');
   }
   
   static bool ParseLong( char *&p, long int &value)
   {
      char *end;
      errno = 0;
      value = strtol( p, &end, 10);
      if(end == p || errno != 0)
      {
         return false;
      }
      p = end;
      return true;
   }
   
   static inline void ParseReal( const char *p, char **end, float &value)
   {
      value = strtof( p, end);
   }
   
   static inline void ParseReal( const char *p, char **end, double &value)
   {
      value = strtod( p, end);
   }
   
   /* row, column and nvals values, nothing else on the line */
   template <typename RealDataType>
   static bool ParseEntry( char *p, const char *end, int nvals, long int &row, long int &col, RealDataType *vals)
   {
      if(!ParseLong( p, row) || !ParseLong( p, col))
      {
         return false;
      }
      for(int i = 0 ; i < nvals ; i ++)
      {
         char *next;
         if(!IsBlank(*p) && *p != '-' && *p != '+')
         {
            return false;
         }
         ParseReal( p, &next, vals[i]);
         if(next == p)
         {
            return false;
         }
         p = next;
      }
      while(IsBlank(*p))
      {
         p ++;
      }
      return p == end;
   }
   
   static inline void SetEntry( float &val, const float *vals) { val = vals[0]; }
   static inline void SetEntry( double &val, const double *vals) { val = vals[0]; }
   static inline void SetEntry( complexs &val, const float *vals) { val = complexs( vals[0], vals[1]); }
   static inline void SetEntry( complexd &val, const double *vals) { val = complexd( vals[0], vals[1]); }
   
   /* the header of a Matrix Market file */
   enum { kMMRows, kMMCols, kMMNnz, kMMDataStart, kMMComplex, kMMSymmetry, kMMHeaderLength };
   
   /* read the header, return NULL or an error message */
   static const char* ReadMMHeader( FILE *f, bool allow_complex, long int *header)
   {
      LineReaderClass   reader( f, 0, 0);
      char              *line;
      size_t            length;
      
      if(reader.Next( line, length) != 1)
      {
         return "no Matrix Market banner";
      }
      std::istringstream banner( std::string( line, length));
      std::string words[5];
      for(int i = 0 ; i < 5 ; i ++)
      {
         banner >> words[i];
         if(i > 0)
         {
            for(char &c : words[i])
            {
               c = (char) tolower( (unsigned char)c);
            }
         }
      }
      if(words[0] != "%%MatrixMarket")
      {
         return "no Matrix Market banner";
      }
      if(words[1] != "matrix" || words[2] != "coordinate")
      {
         return "only matrix coordinate files are supported";
      }
      header[kMMComplex] = words[3] == "complex";
      if(words[3] != "real" && words[3] != "integer" && !(header[kMMComplex] && allow_complex))
      {
         return header[kMMComplex] ? "complex file for a real matrix" : "only real, integer and complex values are supported";
      }
      if(words[4] == "general")              { header[kMMSymmetry] = 'G'; }
      else if(words[4] == "symmetric")       { header[kMMSymmetry] = 'S'; }
      else if(words[4] == "hermitian")       { header[kMMSymmetry] = 'H'; }
      else if(words[4] == "skew-symmetric")  { header[kMMSymmetry] = 'K'; }
      else
      {
         return "unknown symmetry in the banner";
      }
      
      int found;
      while((found = reader.Next( line, length)) == 1)
      {
         char *p = line;
         while(IsBlank(*p))
         {
            p ++;
         }
         if(line[0] == '%' || p == line + length)
         {
            continue;
         }
         if(!ParseLong( p, header[kMMRows]) || !ParseLong( p, header[kMMCols]) || !ParseLong( p, header[kMMNnz]) ||
            (p != line + length && !IsBlank(*p)) || header[kMMRows] < 0 || header[kMMCols] < 0 || header[kMMNnz] < 0)
         {
            return "bad size line";
         }
         header[kMMDataStart] = reader.GetPosition();
         return NULL;
      }
      return found == 0 ? "no size line" : "a line is too long";
   }
   
   /* uniform partition, the first n%np parts have one more */
   static void UniformPartition( long int n, int np, std::vector<long int> &starts)
   {
      starts.resize( np + 1);
      for(int i = 0 ; i <= np ; i ++)
      {
         starts[i] = n / np * i + PargemslrMin( (long int)i, n % np);
      }
   }
   
   static inline int UniformOwner( long int i, long int n, int np)
   {
      long int size = n / np, extra = n % np;
      return (int)(i < extra * (size + 1) ? i / (size + 1) : extra + (i - extra * (size + 1)) / size);
   }
   
   /* send in[] to the owners, order[] sorts in[] by the owner. in[] is released. */
   template <typename T>
   static int ExchangeEntries( std::vector<T> &in, const std::vector<int> &order, std::vector<int> &send_counts, std::vector<int> &send_disps,
                               std::vector<int> &recv_counts, std::vector<int> &recv_disps, std::vector<T> &out, MPI_Comm comm)
   {
      std::vector<T> buffer( in.size());
      for(size_t i = 0 ; i < in.size() ; i ++)
      {
         buffer[order[i]] = in[i];
      }
      std::vector<T>().swap( in);
      out.resize( (size_t)recv_disps.back());
      
      MPI_Datatype type;
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Type_contiguous( (int)sizeof(T), MPI_BYTE, &type));
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Type_commit( &type));
      int err = MPI_Alltoallv( buffer.data(), send_counts.data(), send_disps.data(), type,
                               out.data(), recv_counts.data(), recv_disps.data(), type, comm);
      MPI_Type_free( &type);
      PARGEMSLR_RETURN_ON_MPI_ERROR( err);
      return PARGEMSLR_SUCCESS;
   }
   
   template <typename T>
   int ParallelCsrMatrixClass<T>::ReadFromSingleMMFileParallel( const char *matfile, int idxin, parallel_log &parlog)
   {
      typedef typename std::conditional<PargemslrIsDoublePrecision<T>::value, double, float>::type RealDataType;
      
      int         i, err = PARGEMSLR_SUCCESS;
      FILE        *f = NULL;
      const char  *message = NULL;
      long int    file_size = 0, header[kMMHeaderLength] = {0};
      
      MPI_Comm comm;
      int np, myid;
      parlog.GetMpiInfo(np, myid, comm);
      
      /* all ranks return when one of them has an error */
      auto CheckError = [&]() -> int
      {
         int global_err = PARGEMSLR_SUCCESS;
         if(message != NULL)
         {
            printf("Error: Matrix Market file %s, %s on MPI rank %d\n", matfile, message, myid);
            err = PARGEMSLR_ERROR_IO_ERROR;
         }
         int mpi_err = MPI_Allreduce( &err, &global_err, 1, MPI_INT, MPI_MAX, comm);
         if(mpi_err != MPI_SUCCESS)
         {
            global_err = PARGEMSLR_ERROR_FUNCTION_CALL_ERR;
         }
         if(global_err != PARGEMSLR_SUCCESS && f != NULL)
         {
            fclose(f);
            f = NULL;
         }
         return global_err;
      };
      
      /* 1. every rank opens the file, rank 0 reads the header */
      if((f = fopen( matfile, "rb")) == NULL)
      {
         message = "cannot open the file";
      }
      else if(fseeko( f, 0, SEEK_END) != 0 || (file_size = (long int)ftello( f)) < 0)
      {
         message = "cannot get the size of the file";
      }
      else
      {
         setvbuf( f, NULL, _IONBF, 0);
         if(myid == 0)
         {
            message = ReadMMHeader( f, PargemslrIsComplex<T>::value, header);
         }
      }
      PARGEMSLR_RETURN_ON_ERROR( CheckError());
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Bcast( header, kMMHeaderLength, MPI_LONG, 0, comm));
      
      const long int nrow_global = header[kMMRows], ncol_global = header[kMMCols], nnz_file = header[kMMNnz];
      const long int data_start = header[kMMDataStart], data_size = file_size - data_start;
      const int      nvals = header[kMMComplex] ? 2 : 1;
      const bool     mirror = header[kMMSymmetry] != 'G';
      
      long int size_range[2] = {file_size, -file_size}, global_range[2];
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Allreduce( size_range, global_range, 2, MPI_LONG, MPI_MAX, comm));
      if(global_range[0] != -global_range[1])
      {
         message = "the size of the file is not the same on all MPI ranks";
      }
      else if(myid == 0)
      {
         /* an entry with its newline has at least 6 characters */
         if(nnz_file > (data_size + 1) / 6)
         {
            message = "fewer entries than the size line says";
         }
         else if(mirror && nrow_global != ncol_global)
         {
            message = "symmetric but not square";
         }
         else if(nrow_global / np >= INT_MAX - 1 || ncol_global / np >= INT_MAX - 1)
         {
            message = "too many rows or columns for the number of MPI ranks";
         }
      }
      PARGEMSLR_RETURN_ON_ERROR( CheckError());
      
      /* 2. every rank reads the lines that start in its part of the file */
      std::vector<long int> file_starts, row_starts, col_starts;
      UniformPartition( data_size, np, file_starts);
      UniformPartition( nrow_global, np, row_starts);
      UniformPartition( ncol_global, np, col_starts);
      
      const long int file_begin = data_start + file_starts[myid], file_end = data_start + file_starts[myid+1];
      std::vector<long int>   rows, cols;
      std::vector<T>          vals;
      long int                nnz_read = 0, nnz_total = 0, bad_position = -1;
      
      if(file_begin < file_end)
      {
         /* a line that starts before file_begin belongs to the rank before */
         const bool        skip = myid > 0;
         LineReaderClass   reader( f, skip ? file_begin - 1 : file_begin, file_end);
         char              *line;
         size_t            length;
         int               found = 1;
         
         if(nnz_file > 0)
         {
            size_t guess = (size_t)(1.05 * nnz_file * ((double)(file_end - file_begin) / data_size)) + 16;
            guess = mirror ? 2 * guess : guess;
            rows.reserve( guess);
            cols.reserve( guess);
            vals.reserve( guess);
         }
         if(skip)
         {
            found = reader.Next( line, length);
         }
         while(found == 1 && reader.GetPosition() < file_end)
         {
            long int       row, col, position = reader.GetPosition();
            RealDataType   entry[2] = {0, 0};
            T              val;
            
            if((found = reader.Next( line, length)) != 1)
            {
               break;
            }
            while(IsBlank(*line))
            {
               line ++;
               length --;
            }
            if(length == 0)
            {
               continue;
            }
            if(!ParseEntry( line, line + length, nvals, row, col, entry))
            {
               message = "bad entry";
               bad_position = position;
               break;
            }
            if(row < idxin || row - idxin >= nrow_global || col < idxin || col - idxin >= ncol_global)
            {
               message = "index out of range";
               bad_position = position;
               break;
            }
            row -= idxin;
            col -= idxin;
            nnz_read ++;
            SetEntry( val, entry);
            rows.push_back( row);
            cols.push_back( col);
            vals.push_back( val);
            if(mirror && row != col)
            {
               /* the imaginary part of a real file stays +0 */
               if(header[kMMSymmetry] == 'K')
               {
                  entry[0] = -entry[0];
               }
               if(nvals == 2 && header[kMMSymmetry] != 'S')
               {
                  entry[1] = -entry[1];
               }
               SetEntry( val, entry);
               rows.push_back( col);
               cols.push_back( row);
               vals.push_back( val);
            }
         }
         if(found == -1)
         {
            message = "a line is too long";
            bad_position = reader.GetPosition();
         }
         if(ferror(f))
         {
            message = "cannot read the file";
            bad_position = -1;
         }
         if(message == NULL && rows.size() > (size_t)INT_MAX)
         {
            message = "too many entries for the number of MPI ranks";
         }
      }
      char text[128];
      if(bad_position >= 0)
      {
         snprintf( text, sizeof(text), "%s in the line at byte %ld", message, bad_position);
         message = text;
      }
      PARGEMSLR_RETURN_ON_ERROR( CheckError());
      fclose(f);
      f = NULL;
      
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Allreduce( &nnz_read, &nnz_total, 1, MPI_LONG, MPI_SUM, comm));
      if(nnz_total != nnz_file && myid == 0)
      {
         snprintf( text, sizeof(text), "%ld entries but the size line says %ld", nnz_total, nnz_file);
         message = text;
      }
      PARGEMSLR_RETURN_ON_ERROR( CheckError());
      
      /* 3. send the entries to the owners of the rows, the order of the file is kept */
      const int         nnz_send = (int)rows.size(), nrow_local = (int)(row_starts[myid+1] - row_starts[myid]);
      std::vector<int>  send_counts( np, 0), recv_counts( np), send_disps( np + 1, 0), recv_disps( np + 1, 0), next, order( nnz_send);
      for(i = 0 ; i < nnz_send ; i ++)
      {
         send_counts[UniformOwner( rows[i], nrow_global, np)] ++;
      }
      PARGEMSLR_RETURN_ON_MPI_ERROR( MPI_Alltoall( send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm));
      long int nnz_recv = 0;
      for(i = 0 ; i < np ; i ++)
      {
         nnz_recv += recv_counts[i];
      }
      if(nnz_recv > INT_MAX)
      {
         message = "too many entries for one MPI rank";
      }
      PARGEMSLR_RETURN_ON_ERROR( CheckError());
      for(i = 0 ; i < np ; i ++)
      {
         send_disps[i+1] = send_disps[i] + send_counts[i];
         recv_disps[i+1] = recv_disps[i] + recv_counts[i];
      }
      next.assign( send_disps.begin(), send_disps.end() - 1);
      for(i = 0 ; i < nnz_send ; i ++)
      {
         order[i] = next[UniformOwner( rows[i], nrow_global, np)] ++;
      }
      
      std::vector<long int>   local_rows, local_cols;
      std::vector<T>          local_vals;
      err = ExchangeEntries( rows, order, send_counts, send_disps, recv_counts, recv_disps, local_rows, comm); PARGEMSLR_RETURN_ON_ERROR(err);
      err = ExchangeEntries( cols, order, send_counts, send_disps, recv_counts, recv_disps, local_cols, comm); PARGEMSLR_RETURN_ON_ERROR(err);
      err = ExchangeEntries( vals, order, send_counts, send_disps, recv_counts, recv_disps, local_vals, comm); PARGEMSLR_RETURN_ON_ERROR(err);
      
      /* 4. local rows in CSR format */
      std::vector<long int> dist_i( (size_t)nrow_local + 1, 0);
      order.resize( (size_t)nnz_recv);
      for(i = 0 ; i < (int)nnz_recv ; i ++)
      {
         dist_i[local_rows[i] - row_starts[myid] + 1] ++;
      }
      for(i = 0 ; i < nrow_local ; i ++)
      {
         dist_i[i+1] += dist_i[i];
      }
      for(i = 0 ; i < (int)nnz_recv ; i ++)
      {
         order[i] = (int)(dist_i[local_rows[i] - row_starts[myid]] ++);
      }
      for(i = nrow_local ; i > 0 ; i --)
      {
         dist_i[i] = dist_i[i-1];
      }
      dist_i[0] = 0;
      std::vector<long int>().swap( local_rows);
      
      std::vector<long int> dist_j( (size_t)nnz_recv);
      for(i = 0 ; i < (int)nnz_recv ; i ++)
      {
         dist_j[order[i]] = local_cols[i];
      }
      std::vector<long int>().swap( local_cols);
      std::vector<T> dist_data( (size_t)nnz_recv);
      for(i = 0 ; i < (int)nnz_recv ; i ++)
      {
         dist_data[order[i]] = local_vals[i];
      }
      std::vector<T>().swap( local_vals);
      std::vector<int>().swap( order);
      
      return this->ReadFromDistributedCSR( row_starts.data(), col_starts.data(), 0, dist_i.data(), dist_j.data(), dist_data.data(), parlog);
   }
   template int ParallelCsrMatrixClass<float>::ReadFromSingleMMFileParallel( const char *matfile, int idxin, parallel_log &parlog);
   template int ParallelCsrMatrixClass<double>::ReadFromSingleMMFileParallel( const char *matfile, int idxin, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexs>::ReadFromSingleMMFileParallel( const char *matfile, int idxin, parallel_log &parlog);
   template int ParallelCsrMatrixClass<complexd>::ReadFromSingleMMFileParallel( const char *matfile, int idxin, parallel_log &parlog);
   
}
