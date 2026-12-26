/**
 * @file parallel_gemslr_block.cpp
 * @brief Low-rank setup of the parallel GeMSLR with blocks of vectors.
 * @details Block thick-restart Arnoldi: the Krylov-Schur form of Stewart (SIAM J. Matrix Anal. Appl. 23, 2001)
 *          with blocks as in Zhou and Saad (Numer. Algorithms 47, 2008). Every step applies EB^{-1}FC^{-1} to
 *          a block, so the triangular solves run with several right-hand sides.
 */

#include <vector>
#include <algorithm>
#include <limits>
#include "../utils/memory.hpp"
#include "../utils/parallel.hpp"
#include "../utils/utils.hpp"
#include "../vectors/vector.hpp"
#include "../vectors/sequential_vector.hpp"
#include "../vectors/parallel_vector.hpp"
#include "../matrices/matrix.hpp"
#include "../matrices/matrixops.hpp"
#include "../matrices/csr_matrix.hpp"
#include "../matrices/dense_matrix.hpp"
#include "../matrices/parallel_csr_matrix.hpp"
#include "ilu.hpp"
#include "gemslr.hpp"
#include "parallel_gemslr.hpp"

namespace pargemslr
{
   /*------------------------------------------------------------------------
    * 1: EB^{-1}FC^{-1} on a block of vectors
    *------------------------------------------------------------------------*/
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::SolveBMultiRhs( int nrhs, DataType *x, int ldx, DataType *rhs, int ldrhs, int level)
   {
      int err = PARGEMSLR_SUCCESS;
      typedef IluClass<CsrMatrixClass<DataType>, SequentialVectorClass<DataType>, DataType> LocalIluType;
      
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType> &level_str = this->_levs_v[level];
      int i, ncomp = level_str._ncomps, n_start = this->_lev_ptr_v[level];
      
#ifdef PARGEMSLR_OPENMP
#pragma omp parallel for private(i) reduction(max:err) PARGEMSLR_OPENMP_SCHEDULE_DEFAULT
#endif
      for(i = 0 ; i < ncomp ; i ++)
      {
         int n1 = this->_dom_ptr_v2[level][i] - n_start;
         int n2 = this->_dom_ptr_v2[level][i+1] - n_start;
         SolverClass<CsrMatrixClass<DataType>, SequentialVectorClass<DataType>, DataType> *solver = 
                     (level_str._B_solver != NULL) ? level_str._B_solver[i] : level_str._B_precond[i];
         
         LocalIluType *ilup = dynamic_cast<LocalIluType*>(solver);
         if(ilup != NULL)
         {
            err = PargemslrMax( err, ilup->SolveMultiRhs( nrhs, x + n1, ldx, rhs + n1, ldrhs));
         }
         else
         {
            for(int k = 0 ; k < nrhs ; k ++)
            {
               SequentialVectorClass<DataType> xi, rhsi;
               xi.SetupPtr( x + n1 + (size_t)k*ldx, n2 - n1, this->_location);
               rhsi.SetupPtr( rhs + n1 + (size_t)k*ldrhs, n2 - n1, this->_location);
               err = PargemslrMax( err, solver->Solve( xi, rhsi));
            }
         }
      }
      
      return err;
   }
   
   /* CommunicationHelperClass::DataTransfer (or DataTransferReverse) on nrhs columns, one message per neighbor */
   template <typename DataType>
   static int BlockTransfer( CommunicationHelperClass &helper, int nrhs, const DataType *x, int ldx, DataType *y, int ldy, bool reverse)
   {
      std::vector<vector_int>    &sidx = reverse ? helper._recv_idx_v2 : helper._send_idx_v2;
      std::vector<vector_int>    &ridx = reverse ? helper._send_idx_v2 : helper._recv_idx_v2;
      vector_int                 &sto = reverse ? helper._recv_from_v : helper._send_to_v;
      vector_int                 &rfrom = reverse ? helper._send_to_v : helper._recv_from_v;
      int                        i, j, k, idx, np, myid;
      int                        nsends = (int)sidx.size(), nrecvs = (int)ridx.size();
      size_t                     ns = 0, nr = 0;
      MPI_Comm                   comm;
      
      helper.GetMpiInfo(np, myid, comm);
      
      std::vector<size_t> sptr(nsends+1, 0), rptr(nrecvs+1, 0);
      for(i = 0 ; i < nsends ; i ++)
      {
         ns += (size_t)sidx[i].GetLengthLocal()*nrhs;
         sptr[i+1] = ns;
      }
      for(i = 0 ; i < nrecvs ; i ++)
      {
         nr += (size_t)ridx[i].GetLengthLocal()*nrhs;
         rptr[i+1] = nr;
      }
      
      std::vector<DataType>      sbuff(ns), rbuff(nr);
      std::vector<MPI_Request>   requests(nsends+nrecvs);
      for(i = 0 ; i < nrecvs ; i ++)
      {
         PARGEMSLR_MPI_CALL( PargemslrMpiIrecv( rbuff.data() + rptr[i], (int)(rptr[i+1]-rptr[i]), rfrom[i], 0, comm, &requests[i]) );
      }
      for(i = 0 ; i < nsends ; i ++)
      {
         int         len = sidx[i].GetLengthLocal();
         const int   *map = sidx[i].GetData();
         DataType    *b = sbuff.data() + sptr[i];
         for(k = 0 ; k < nrhs ; k ++)
         {
            const DataType *xk = x + (size_t)k*ldx;
            for(j = 0 ; j < len ; j ++)
            {
               *b++ = xk[map[j]];
            }
         }
         PARGEMSLR_MPI_CALL( PargemslrMpiIsend( sbuff.data() + sptr[i], (int)(sptr[i+1]-sptr[i]), sto[i], 0, comm, &requests[nrecvs+i]) );
      }
      for(i = 0 ; i < nrecvs ; i ++)
      {
         PARGEMSLR_MPI_CALL( MPI_Waitany( nrecvs, requests.data(), &idx, MPI_STATUS_IGNORE) );
         int            len = ridx[idx].GetLengthLocal();
         const int      *map = ridx[idx].GetData();
         const DataType *b = rbuff.data() + rptr[idx];
         for(k = 0 ; k < nrhs ; k ++)
         {
            DataType *yk = y + (size_t)k*ldy;
            for(j = 0 ; j < len ; j ++)
            {
               yk[map[j]] = *b++;
            }
         }
      }
      PARGEMSLR_MPI_CALL( MPI_Waitall( nsends, requests.data() + nrecvs, MPI_STATUSES_IGNORE) );
      
      return PARGEMSLR_SUCCESS;
   }
   
   /* Y = alpha*A*X + beta*Y */
   template <typename DataType>
   static int ParCsrMatMat( ParallelCsrMatrixClass<DataType> &A, int nrhs, const DataType &alpha, DataType *x, int nx, int ldx,
                             const DataType &beta, DataType *y, int ny, int ldy)
   {
      int err = PARGEMSLR_SUCCESS;
      
      if( !(A._comm_helper._is_ready) )
      {
         A.SetupMatvec();
      }
      
      int                     nh = A._comm_helper._n_out;
      std::vector<DataType>   halo((size_t)nh*nrhs);
      BlockTransfer( A._comm_helper, nrhs, x, ldx, halo.data(), nh, false);
      
      for(int k = 0 ; k < nrhs ; k ++)
      {
         SequentialVectorClass<DataType> xk, hk, yk;
         xk.SetupPtr( x + (size_t)k*ldx, nx, kMemoryHost);
         yk.SetupPtr( y + (size_t)k*ldy, ny, kMemoryHost);
         err = PargemslrMax( err, A.GetDiagMat().MatVec( 'N', alpha, xk, beta, yk));
         if(nh > 0)
         {
            hk.SetupPtr( halo.data() + (size_t)k*nh, nh, kMemoryHost);
            err = PargemslrMax( err, A.GetOffdMat().MatVec( 'N', alpha, hk, DataType(1.0), yk));
         }
      }
      
      return err;
   }
   
   /* y := y + x */
   template <typename DataType>
   static void BlockAdd( int n, int nrhs, const DataType *x, int ldx, DataType *y, int ldy)
   {
      for(int k = 0 ; k < nrhs ; k ++)
      {
         const DataType *xk = x + (size_t)k*ldx;
         DataType *yk = y + (size_t)k*ldy;
         for(int i = 0 ; i < n ; i ++)
         {
            yk[i] += xk[i];
         }
      }
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::SolveLevelGemslrMultiRhs( int nrhs, DataType *x_out, int nx, int ldx, DataType *rhs_in, int ldrhs, int level)
   {
      int err = PARGEMSLR_SUCCESS;
      /* same steps as SolveLevelGemslr in the setup phase */
      int                                                          n, nu, nl, ldx_out = ldx;
      DataType                                                     zero(0.0), mone(-1.0);
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType>  &level_str = this->_levs_v[level];
      bool                                                         apply_perm = level_str._comm_helper._is_ready;
      std::vector<DataType>                                        sol_buff, rhs_buff;
      DataType                                                     *x = x_out, *rhs = rhs_in;
#ifdef PARGEMSLR_TIMING
      int np, myid;
      MPI_Comm comm;
      this->_matrix->GetMpiInfo(np, myid, comm);
#endif
      
      n = nx;
      if(apply_perm)
      {
         n = level_str._rhs_temp.GetLengthLocal();
         rhs_buff.resize((size_t)n*nrhs);
         sol_buff.resize((size_t)n*nrhs);
         BlockTransfer( level_str._comm_helper, nrhs, rhs_in, ldrhs, rhs_buff.data(), n, false);
         x = sol_buff.data();
         rhs = rhs_buff.data();
         ldx = n;
         ldrhs = n;
      }
      
      if(level == this->_nlev_used - 1)
      {
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_SOLVELU_L, err = PargemslrMax( err, this->SolveBMultiRhs( nrhs, x, ldx, rhs, ldrhs, level)));
      }
      else
      {
         nu = level_str._F_mat.GetNumRowsLocal();
         nl = level_str._E_mat.GetNumRowsLocal();
         
         std::vector<DataType>   z_buff((size_t)(nu+nl)*nrhs);
         int                     ldz = nu + nl;
         DataType                *zu = z_buff.data(), *zl = zu + nu;
         
         /* z_l = rhs_l - E*(B\rhs_u) */
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_SOLVELU, err = PargemslrMax( err, this->SolveBMultiRhs( nrhs, zu, ldz, rhs, ldrhs, level)));
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_EMV, err = PargemslrMax( err, ParCsrMatMat( level_str._E_mat, nrhs, mone, zu, nu, ldz, zero, zl, nl, ldz)));
         BlockAdd( nl, nrhs, rhs + nu, ldrhs, zl, ldz);
         
         /* low-rank correction, z_l = z_l + W*H*W'*z_l */
         if(level_str._lrc > 0)
         {
            PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_SOLVELR, err = PargemslrMax( err, this->ApplyLowRankMultiRhs( nrhs, zl, nl, ldz, level)));
         }
         
         err = PargemslrMax( err, this->SolveLevelGemslrMultiRhs( nrhs, x + nu, nl, ldx, zl, ldz, level+1));
         
         /* x_u = B\(rhs_u - F*x_l) */
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_FMV, err = PargemslrMax( err, ParCsrMatMat( level_str._F_mat, nrhs, mone, x + nu, nl, ldx, zero, zu, nu, ldz)));
         BlockAdd( nu, nrhs, rhs, ldrhs, zu, ldz);
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_SOLVELU, err = PargemslrMax( err, this->SolveBMultiRhs( nrhs, x, ldx, zu, ldz, level)));
      }
      
      if(apply_perm)
      {
         BlockTransfer( level_str._comm_helper, nrhs, sol_buff.data(), n, x_out, ldx_out, true);
      }
      
      return err;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::ApplyLowRankMultiRhs( int nrhs, DataType *z, int n, int ldz, int level)
   {
      int err = PARGEMSLR_SUCCESS;
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType> &level_str = this->_levs_v[level];
      
      MPI_Comm                      comm;
      int                           np, myid;
      int                           rank = level_str._lrc;
      DataType                      one(1.0), zero(0.0);
      DenseMatrixClass<DataType>    Z, S;
      std::vector<DataType>         s_buff((size_t)rank*nrhs);
      
      this->_matrix->GetMpiInfo(np, myid, comm);
      
      S.SetupPtr( s_buff.data(), rank, nrhs, rank, kMemoryHost);
      if(n > 0)
      {
         Z.SetupPtr( z, n, nrhs, ldz, kMemoryHost);
         err = PargemslrMax( err, DenseMatrixMatMat( one, level_str._Wk, 'C', Z, 'N', zero, S));
      }
      if(np > 1)
      {
         PARGEMSLR_MPI_CALL( PargemslrMpiAllreduceInplace( s_buff.data(), rank*nrhs, MPI_SUM, comm) );
      }
      if(n > 0)
      {
         err = PargemslrMax( err, DenseMatrixMatMat( one, level_str._WHk, 'N', S, 'N', one, Z));
      }
      
      return err;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::CMatVecMultiRhs( int level, int nrhs, const DataType &alpha, DataType *x, int nx, int ldx, DataType *y, int ldy)
   {
      int err = PARGEMSLR_SUCCESS;
      /* Y = alpha*C*X, see CMatVec; C is the whole matrix [B F; E C] of the next level */
      if(level == this->_nlev_used - 1)
      {
         return err;
      }
      
      int                                                         i, k, n = nx, ldy_out = ldy;
      DataType                                                    one(1.0), zero(0.0), *y_out = y;
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType> &leveld_str = this->_levs_v[level+1];
      bool                                                        apply_perm = leveld_str._comm_helper._is_ready;
      std::vector<DataType>                                       x_buff, y_buff;
#ifdef PARGEMSLR_TIMING
      int np, myid;
      MPI_Comm comm;
      this->_matrix->GetMpiInfo(np, myid, comm);
#endif
      
      if(apply_perm)
      {
         n = leveld_str._comm_helper._n_out;
         x_buff.resize((size_t)n*nrhs);
         y_buff.resize((size_t)n*nrhs);
         BlockTransfer( leveld_str._comm_helper, nrhs, x, ldx, x_buff.data(), n, false);
         x = x_buff.data();
         y = y_buff.data();
         ldx = n;
         ldy = n;
      }
      
      if(level == this->_nlev_used - 2)
      {
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_CMV, err = PargemslrMax( err, ParCsrMatMat( leveld_str._C_mat, nrhs, alpha, x, n, ldx, zero, y, n, ldy)));
      }
      else
      {
         int                     nu = leveld_str._F_mat.GetNumRowsLocal(), nl = leveld_str._E_mat.GetNumRowsLocal();
         int                     n_start = this->_lev_ptr_v[level+1];
         std::vector<DataType>   w((size_t)nl*nrhs);
         
         err = PargemslrMax( err, this->CMatVecMultiRhs( level+1, nrhs, alpha, x + nu, nl, ldx, w.data(), nl));
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_FMV, err = PargemslrMax( err, ParCsrMatMat( leveld_str._F_mat, nrhs, alpha, x + nu, nl, ldx, zero, y, nu, ldy)));
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_EMV, err = PargemslrMax( err, ParCsrMatMat( leveld_str._E_mat, nrhs, alpha, x, nu, ldx, zero, y + nu, nl, ldy)));
         BlockAdd( nl, nrhs, w.data(), nl, y + nu, ldy);
         for(i = 0 ; i < leveld_str._ncomps ; i ++)
         {
            int n1 = this->_dom_ptr_v2[level+1][i] - n_start;
            int n2 = this->_dom_ptr_v2[level+1][i+1] - n_start;
            for(k = 0 ; k < nrhs ; k ++)
            {
               SequentialVectorClass<DataType> xi, yi;
               xi.SetupPtr( x + n1 + (size_t)k*ldx, n2 - n1, kMemoryHost);
               yi.SetupPtr( y + n1 + (size_t)k*ldy, n2 - n1, kMemoryHost);
               err = PargemslrMax( err, leveld_str._B_mat_v[i].MatVec( 'N', alpha, xi, one, yi));
            }
         }
      }
      
      if(apply_perm)
      {
         BlockTransfer( leveld_str._comm_helper, nrhs, y, ldy, y_out, ldy_out, true);
      }
      
      return err;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::EBFCMatMat( int level, int nrhs, DataType *x, int ldx, DataType *y, int ldy)
   {
      int err = PARGEMSLR_SUCCESS;
      /* Y = X - C_i*Z + E*(B\(F*Z)) with Z = C\X, see EBFCMatVec */
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType> &level_str = this->_levs_v[level];
      int                     nu = level_str._F_mat.GetNumRowsLocal(), nl = level_str._E_mat.GetNumRowsLocal();
      DataType                one(1.0), zero(0.0), mone(-1.0);
      std::vector<DataType>   zl((size_t)nl*nrhs), zu((size_t)nu*nrhs), yu((size_t)nu*nrhs);
#ifdef PARGEMSLR_TIMING
      int np, myid;
      MPI_Comm comm;
      this->_matrix->GetMpiInfo(np, myid, comm);
#endif
      
      err = PargemslrMax( err, this->SolveLevelGemslrMultiRhs( nrhs, zl.data(), nl, nl, x, ldx, level+1));
      
      err = PargemslrMax( err, this->CMatVecMultiRhs( level, nrhs, mone, zl.data(), nl, nl, y, ldy));
      BlockAdd( nl, nrhs, x, ldx, y, ldy);
      
      PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_FMV, err = PargemslrMax( err, ParCsrMatMat( level_str._F_mat, nrhs, one, zl.data(), nl, nl, zero, zu.data(), nu, nu)));
      PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_SOLVELU, err = PargemslrMax( err, this->SolveBMultiRhs( nrhs, yu.data(), nu, zu.data(), nu, level)));
      PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_EMV, err = PargemslrMax( err, ParCsrMatMat( level_str._E_mat, nrhs, one, yu.data(), nu, nu, one, y, nl, ldy)));
      
      return err;
   }
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrEBFCMatrixClass<MatrixType, VectorType, DataType>::MatMat( int nrhs, DataType *x, int ldx, DataType *y, int ldy)
   {
      PARGEMSLR_CHKERR(this->_gemslr == NULL);
      int err = PARGEMSLR_SUCCESS;
      
      if(this->_option == kGemslrGlobalPrecondGeMSLR && this->_gemslr->IsBlockEBFCSupported())
      {
         err = this->_gemslr->EBFCMatMat( this->_level, nrhs, x, ldx, y, ldy);
         this->_err = PargemslrMax( this->_err, err);
         return err;
      }
      
      /* one by one */
      VectorType xk, yk;
      this->SetupVectorPtrStr(xk);
      this->SetupVectorPtrStr(yk);
      for(int k = 0 ; k < nrhs ; k ++)
      {
         xk.UpdatePtr( x + (size_t)k*ldx, this->GetDataLocation());
         yk.UpdatePtr( y + (size_t)k*ldy, this->GetDataLocation());
         err = PargemslrMax( err, this->MatVec( 'N', DataType(1.0), xk, DataType(0.0), yk));
      }
      return err;
   }
   template int precond_gemslrebfc_csr_par_float::MatMat( int nrhs, float *x, int ldx, float *y, int ldy);
   template int precond_gemslrebfc_csr_par_double::MatMat( int nrhs, double *x, int ldx, double *y, int ldy);
   template int precond_gemslrebfc_csr_par_complexs::MatMat( int nrhs, complexs *x, int ldx, complexs *y, int ldy);
   template int precond_gemslrebfc_csr_par_complexd::MatMat( int nrhs, complexd *x, int ldx, complexd *y, int ldy);
   
   /*------------------------------------------------------------------------
    * 2: Block Arnoldi
    *------------------------------------------------------------------------*/
   
   /* real and complex Schur helpers with one interface, w = wr + i*wi */
   template <typename T>
   static void BlockSchur( DenseMatrixClass<T> &H, DenseMatrixClass<T> &Q, SequentialVectorClass<T> &wr, SequentialVectorClass<T> &wi)
   {
      H.Schur( Q, wr, wi);
   }
   
   template <typename T>
   static void BlockSchur( DenseMatrixClass<ComplexValueClass<T> > &H, DenseMatrixClass<ComplexValueClass<T> > &Q, SequentialVectorClass<ComplexValueClass<T> > &w, SequentialVectorClass<ComplexValueClass<T> > &)
   {
      H.Schur( Q, w);
   }
   
   template <typename T>
   static void BlockEig( DenseMatrixClass<T> &H, DenseMatrixClass<T> &QE, SequentialVectorClass<T> &wr, SequentialVectorClass<T> &wi)
   {
      H.HessEig( QE, wr, wi);
   }
   
   template <typename T>
   static void BlockEig( DenseMatrixClass<ComplexValueClass<T> > &H, DenseMatrixClass<ComplexValueClass<T> > &QE, SequentialVectorClass<ComplexValueClass<T> > &w, SequentialVectorClass<ComplexValueClass<T> > &)
   {
      H.HessEig( QE, w);
   }
   
   template <typename T>
   static void BlockOrdSchur( DenseMatrixClass<T> &H, DenseMatrixClass<T> &Q, SequentialVectorClass<T> &wr, SequentialVectorClass<T> &wi, vector_int &select)
   {
      H.OrdSchur( Q, wr, wi, select);
   }
   
   template <typename T>
   static void BlockOrdSchur( DenseMatrixClass<ComplexValueClass<T> > &H, DenseMatrixClass<ComplexValueClass<T> > &Q, SequentialVectorClass<ComplexValueClass<T> > &w, SequentialVectorClass<ComplexValueClass<T> > &, vector_int &select)
   {
      H.OrdSchur( Q, w, select);
   }
   
   /* true if i and i+1 are a complex conjugate pair of a real matrix */
   template <typename T>
   static bool BlockIsPair( SequentialVectorClass<T> &wi, int i, int m)
   {
      return i < m-1 && wi[i] > T() && wi[i] == -wi[i+1];
   }
   
   template <typename T>
   static bool BlockIsPair( SequentialVectorClass<ComplexValueClass<T> > &, int, int)
   {
      return false;
   }
   
   template <typename T>
   static T BlockEigAbs( SequentialVectorClass<T> &wr, SequentialVectorClass<T> &wi, int i)
   {
      return PargemslrAbs( ComplexValueClass<T>( wr[i], wi[i]) );
   }
   
   template <typename T>
   static T BlockEigAbs( SequentialVectorClass<ComplexValueClass<T> > &w, SequentialVectorClass<ComplexValueClass<T> > &, int i)
   {
      return PargemslrAbs( w[i] );
   }
   
   /* s = V(:,k0:k1)'*W, W = W - V(:,k0:k1)*s for p columns, host only */
   template <typename DataType>
   static void BlockProject( DenseMatrixClass<DataType> &V, int n, int k0, int k1, DataType *w, int p, std::vector<DataType> &s, int np, MPI_Comm comm)
   {
      const int                        k = k1 - k0;
      DataType                         one(1.0), zero(0.0), mone(-1.0);
      DenseMatrixClass<DataType>       Vk, W, S;
      SequentialVectorClass<DataType>  wv, sv;
      
      s.assign( (size_t)k*p, zero);
      if(k == 0)
      {
         return;
      }
      if(n > 0)
      {
         Vk.SetupPtr( V, 0, k0, n, k);
      }
      if(n > 0 && p == 1)
      {
         wv.SetupPtr( w, n, kMemoryHost);
         sv.SetupPtr( s.data(), k, kMemoryHost);
         Vk.MatVec( 'C', one, wv, zero, sv);
      }
      else if(n > 0)
      {
         S.SetupPtr( s.data(), k, p, k, kMemoryHost);
         W.SetupPtr( w, n, p, V.GetLeadingDimension(), kMemoryHost);
         DenseMatrixMatMat( one, Vk, 'C', W, 'N', zero, S);
      }
      if(np > 1)
      {
         PARGEMSLR_MPI_CALL( PargemslrMpiAllreduceInplace( s.data(), k*p, MPI_SUM, comm) );
      }
      if(n > 0 && p == 1)
      {
         Vk.MatVec( 'N', mone, sv, one, wv);
      }
      else if(n > 0)
      {
         DenseMatrixMatMat( mone, Vk, 'N', S, 'N', one, W);
      }
   }
   
   /* Orthogonalize V(:,k:k+p) against V(:,0:k) and itself, twice.
    * H(0:k+p,jh:jh+p) gets the coefficients (skipped if jh < 0). A column that depends on the others gets a zero
    * coefficient and is replaced by a random one. Returns false if an entry is Inf or NaN. */
   template <class VectorType, typename DataType, typename RealDataType>
   static bool BlockOrthogonalize( DenseMatrixClass<DataType> &V, int k, int p, DenseMatrixClass<DataType> &H, int jh, VectorType &v, RealDataType tol_orth, int np, MPI_Comm comm)
   {
      int                        i, j, n = V.GetNumRowsLocal(), ldv = V.GetLeadingDimension();
      DataType                   *W = V.GetData() + (size_t)k*ldv;
      std::vector<DataType>      s;
      std::vector<RealDataType>  norm0(p);
      RealDataType               t, t1;
      const RealDataType         rmax = std::numeric_limits<RealDataType>::max();
      const RealDataType         eps = std::numeric_limits<RealDataType>::epsilon();
      
      for(j = 0 ; j < p ; j ++)
      {
         v.UpdatePtr( W + (size_t)j*ldv, kMemoryHost);
         v.Norm2(norm0[j]);
         if(!(norm0[j] <= rmax))
         {
            return false;
         }
      }
      
      for(int pass = 0 ; pass < 2 ; pass ++)
      {
         BlockProject( V, n, 0, k, W, p, s, np, comm);
         if(jh >= 0)
         {
            for(j = 0 ; j < p ; j ++)
            {
               for(i = 0 ; i < k ; i ++)
               {
                  H(i, jh+j) += s[(size_t)j*k+i];
               }
            }
         }
      }
      
      for(j = 0 ; j < p ; j ++)
      {
         DataType *wj = W + (size_t)j*ldv;
         v.UpdatePtr( wj, kMemoryHost);
         v.Norm2(t);
         
         /* twice against the new columns; if most of it cancels, once more against all columns */
         const RealDataType t0 = t;
         for(int pass = 0 ; pass < 3 ; pass ++)
         {
            if(pass == 2 && t > RealDataType(0.1)*t0)
            {
               break;
            }
            const int k0 = pass < 2 ? k : 0;
            BlockProject( V, n, k0, k+j, wj, 1, s, np, comm);
            if(jh >= 0)
            {
               for(i = k0 ; i < k+j ; i ++)
               {
                  H(i, jh+j) += s[i-k0];
               }
            }
            v.Norm2(t);
            if(!(t <= rmax))
            {
               return false;
            }
            if(t <= tol_orth || t <= RealDataType(10.0)*eps*norm0[j])
            {
               break;
            }
         }
         
         if(t > tol_orth && t > RealDataType(10.0)*eps*norm0[j])
         {
            v.Scale( DataType(RealDataType(1.0)/t) );
            if(jh >= 0)
            {
               H(k+j, jh+j) = t;
            }
            continue;
         }
         
         /* the column depends on the others, go on with a random one */
         bool found = false;
         for(int tries = 0 ; tries < 3 && !found ; tries ++)
         {
            v.Rand();
            v.Norm2(t1);
            if(t1 > RealDataType())
            {
               v.Scale( DataType(RealDataType(1.0)/t1) );
               for(int pass = 0 ; pass < 3 ; pass ++)
               {
                  BlockProject( V, n, 0, k+j, wj, 1, s, np, comm);
               }
               v.Norm2(t);
               if(t > RealDataType(1e3)*eps)
               {
                  v.Scale( DataType(RealDataType(1.0)/t) );
                  /* clean up what the scaling amplified */
                  BlockProject( V, n, 0, k+j, wj, 1, s, np, comm);
                  v.Norm2(t);
                  v.Scale( DataType(RealDataType(1.0)/t) );
                  found = true;
               }
            }
         }
         if(!found)
         {
            /* nothing left, a zero column keeps A*V = V*H true */
            v.Fill( DataType(0.0) );
         }
      }
      return true;
   }
   
   /* Block thick-restart Arnoldi. V(:,0:p) holds the start block. On return the first columns of V and H are a
    * partial Schur decomposition A*V ~ V*H with the wanted eigenvalues of largest magnitude (at most rank_keep, or
    * one more for a complex pair). After the last restart, eigenvalues within 5*tol_eig are kept as well
    * (G ~ G*W*W' in SetupLowRankBlock tolerates them), or all of them with keep_all.
    * E = A*V - V*H. Returns the number of columns. */
   template <class VectorType, class MatrixType, typename DataType, typename RealDataType>
   static int BlockArnoldiThickRestart( MatrixType &A, int p, int msteps, int maxits, int rank, int rank_keep, RealDataType tr_fact,
                                          RealDataType tol_eig, RealDataType tol_orth, bool keep_all, int maxsteps,
                                          DenseMatrixClass<DataType> &V, DenseMatrixClass<DataType> &H, DenseMatrixClass<DataType> &E)
   {
      int                                 i, j, b, m = 0, its, trlen = 0, nblocks, nconv, nsel = 0;
      int                                 n = V.GetNumRowsLocal(), ldv = V.GetLeadingDimension();
      int                                 np, myid;
      MPI_Comm                            comm;
      DataType                            one(1.0), zero(0.0);
      VectorType                          v;
      DenseMatrixClass<DataType>          T, Q, QE, HB, BQ, R, V1;
      SequentialVectorClass<DataType>     wr, wi;
      
      A.GetMpiInfo( np, myid, comm);
      A.SetupVectorPtrStr(v);
      
      tol_orth = PargemslrMax( tol_orth, std::numeric_limits<RealDataType>::epsilon());
      tol_eig = PargemslrMax( tol_eig, std::numeric_limits<RealDataType>::epsilon());
      const RealDataType tol_keep = RealDataType(5.0)*tol_eig;
      
      if(!BlockOrthogonalize( V, 0, p, H, -1, v, tol_orth, np, comm))
      {
         return 0;
      }
      
      for(its = 1 ; its <= maxits ; its ++)
      {
         /* 1: extend the basis from trlen, V(:,trlen:trlen+p) is the active block */
         nblocks = PargemslrMax( (PargemslrMin( msteps + trlen, maxsteps) - trlen + p - 1) / p, 1);
         for(b = 0 ; b < nblocks ; b ++)
         {
            j = trlen + b*p;
            PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_EBFC, A.MatMat( p, V.GetData() + (size_t)j*ldv, ldv, V.GetData() + (size_t)(j+p)*ldv, ldv));
            bool finite = false;
            PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_MGS, finite = BlockOrthogonalize( V, j+p, p, H, j, v, tol_orth, np, comm));
            if(!finite)
            {
               /* the operator failed (for example a B solve), no correction on this level */
               PARGEMSLR_WARNING("Arnoldi got Inf or NaN, no low-rank correction on this level.");
               return 0;
            }
         }
         m = trlen + nblocks*p;
         
         /* 2: Schur form T = Q'*H*Q, residuals from the last block row of H */
         T.Setup( m, m, kMemoryHost, true);
         for(j = 0 ; j < m ; j ++)
         {
            for(i = 0 ; i < m ; i ++)
            {
               T(i, j) = H(i, j);
            }
         }
         PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_DECOMP, BlockSchur( T, Q, wr, wi));
         HB.SetupPtr( H, m, 0, p, m);
         BQ.Setup( p, m, kMemoryHost, true);
         DenseMatrixMatMat( one, HB, 'N', Q, 'N', zero, BQ);
         PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_DECOMP, BlockEig( T, QE, wr, wi));
         R.Setup( p, m, kMemoryHost, true);
         DenseMatrixMatMat( one, BQ, 'N', QE, 'N', zero, R);
         
         /* pairs count as one entry of size two */
         std::vector<int>           first, conv, usable;
         std::vector<RealDataType>  mag;
         nconv = 0;
         for(i = 0 ; i < m ; i ++)
         {
            int            nc = BlockIsPair( wi, i, m) ? 2 : 1;
            RealDataType   res = RealDataType(), len = RealDataType();
            for(int c = i ; c < i+nc ; c ++)
            {
               for(j = 0 ; j < p ; j ++)
               {
                  RealDataType a = PargemslrAbs( R(j, c) );
                  res += a*a;
               }
               for(j = 0 ; j < m ; j ++)
               {
                  RealDataType a = PargemslrAbs( QE(j, c) );
                  len += a*a;
               }
            }
            first.push_back(i);
            mag.push_back( BlockEigAbs( wr, wi, i) );
            conv.push_back( std::sqrt(res) < tol_eig * std::sqrt(len) ? 1 : 0 );
            usable.push_back( std::sqrt(res) < tol_keep * std::sqrt(len) ? 1 : 0 );
            nconv += conv.back() * nc;
            i += nc-1;
         }
         
         std::vector<int> order(first.size());
         for(i = 0 ; i < (int)order.size() ; i ++)
         {
            order[i] = i;
         }
         std::stable_sort( order.begin(), order.end(), [&](int x, int y) { return mag[x] > mag[y]; });
         
         vector_int select;
         select.Setup( m, true);
         nsel = 0;
         bool last = nconv >= rank || its == maxits;
         
         /* 3: at the end pick the result, otherwise the converged and the largest other ones to restart with */
         int nother = last ? 0 : PargemslrMin( PargemslrMax( (int)((m - nconv) * tr_fact), 1), maxsteps - nconv);
         for(int step = 0 ; step < 2 ; step ++)
         {
            int nstep = 0;
            for(i = 0 ; i < (int)order.size() ; i ++)
            {
               int  e = order[i], i1 = first[e];
               int  nc = BlockIsPair( wi, i1, m) ? 2 : 1;
               bool take;
               if(last)
               {
                  take = step == 0 && nsel < rank_keep && (conv[e] || usable[e] || keep_all);
               }
               else
               {
                  take = step == 0 ? conv[e] != 0 : (!conv[e] && nstep < nother);
               }
               if(take)
               {
                  for(j = 0 ; j < nc ; j ++)
                  {
                     select[i1+j] = 1;
                  }
                  nsel += nc;
                  nstep += nc;
               }
            }
         }
         if(nsel == 0)
         {
            return 0;
         }
         PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_DECOMP, BlockOrdSchur( T, Q, wr, wi, select));
         
         /* 4: V = V*Q(:,0:nsel), H = [T; last block row of H * Q] */
         DenseMatrixMatMat( one, HB, 'N', Q, 'N', zero, BQ);
         if(n > 0)
         {
            DenseMatrixClass<DataType> Vm, Q1;
            if(last)
            {
               /* the residual lives in the last block of V */
               DenseMatrixClass<DataType> Vp, BQ1;
               Vp.SetupPtr( V, 0, m, n, p);
               BQ1.SetupPtr( BQ, 0, 0, p, nsel);
               E.Setup( n, nsel, kMemoryHost, true);
               DenseMatrixMatMat( one, Vp, 'N', BQ1, 'N', zero, E);
            }
            Vm.SetupPtr( V, 0, 0, n, m);
            Q1.SetupPtr( Q, 0, 0, m, nsel);
            V1.Setup( n, nsel, kMemoryHost, false);
            DenseMatrixMatMat( one, Vm, 'N', Q1, 'N', zero, V1);
            for(j = 0 ; j < nsel ; j ++)
            {
               std::copy( &V1(0, j), &V1(0, j) + n, V.GetData() + (size_t)j*ldv);
            }
            if(!last)
            {
               for(j = 0 ; j < p ; j ++)
               {
                  std::copy( V.GetData() + (size_t)(m+j)*ldv, V.GetData() + (size_t)(m+j)*ldv + n, V.GetData() + (size_t)(nsel+j)*ldv);
               }
            }
         }
         H.Fill(zero);
         for(j = 0 ; j < nsel ; j ++)
         {
            for(i = 0 ; i < nsel ; i ++)
            {
               H(i, j) = T(i, j);
            }
         }
         if(last)
         {
            break;
         }
         for(j = 0 ; j < nsel ; j ++)
         {
            for(i = 0 ; i < p ; i ++)
            {
               H(nsel+i, j) = BQ(i, j);
            }
         }
         trlen = nsel;
      }
      
      return nsel;
   }
   
   /* Subspace iteration with a fixed number of steps, as PargemslrSubSpaceIteration but with the matrix applied to p columns
    * at a time (Halko, Martinsson and Tropp, SIAM Rev. 53, 2011, for the random start). V(:,0:k) holds the start block.
    * On return A*V ~ V*H with the rank eigenvalues of largest magnitude, E = A*V - V*H. Returns the number of columns. */
   template <class VectorType, class MatrixType, typename DataType, typename RealDataType>
   static int BlockSubspaceIteration( MatrixType &A, int p, int k, int maxits, int rank, RealDataType tol_orth, DenseMatrixClass<DataType> &V, DenseMatrixClass<DataType> &H,
                                          DenseMatrixClass<DataType> &E)
   {
      int                                 i, j, its, n = V.GetNumRowsLocal(), ldv = V.GetLeadingDimension();
      int                                 np, myid, nsel = 0;
      MPI_Comm                            comm;
      DataType                            one(1.0), zero(0.0), mone(-1.0);
      VectorType                          v;
      DenseMatrixClass<DataType>          W, T, Q, V1;
      SequentialVectorClass<DataType>     wr, wi;
      
      A.GetMpiInfo( np, myid, comm);
      A.SetupVectorPtrStr(v);
      tol_orth = PargemslrMax( tol_orth, std::numeric_limits<RealDataType>::epsilon());
      W.Setup( n, k, kMemoryHost, true);
      
      for(its = 1 ; its <= maxits ; its ++)
      {
         bool finite = false;
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_MGS, finite = BlockOrthogonalize( V, 0, k, H, -1, v, tol_orth, np, comm));
         if(!finite)
         {
            PARGEMSLR_WARNING("Subspace iteration got Inf or NaN, no low-rank correction on this level.");
            return 0;
         }
         for(j = 0 ; j < k ; j += p)
         {
            PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_EBFC, A.MatMat( PargemslrMin(p, k-j), V.GetData() + (size_t)j*ldv, ldv, W.GetData() + (size_t)j*W.GetLeadingDimension(), W.GetLeadingDimension()));
         }
         if(its < maxits && n > 0)
         {
            for(j = 0 ; j < k ; j ++)
            {
               std::copy( &W(0, j), &W(0, j) + n, V.GetData() + (size_t)j*ldv);
            }
         }
      }
      
      /* T = V'*A*V */
      std::vector<DataType> t_buff((size_t)k*k);
      T.SetupPtr( t_buff.data(), k, k, k, kMemoryHost);
      if(n > 0)
      {
         DenseMatrixClass<DataType> Vk;
         Vk.SetupPtr( V, 0, 0, n, k);
         DenseMatrixMatMat( one, Vk, 'C', W, 'N', zero, T);
      }
      if(np > 1)
      {
         PARGEMSLR_MPI_CALL( PargemslrMpiAllreduceInplace( t_buff.data(), k*k, MPI_SUM, comm) );
      }
      for(i = 0 ; i < k*k ; i ++)
      {
         if(!(PargemslrAbs(t_buff[i]) <= std::numeric_limits<RealDataType>::max()))
         {
            PARGEMSLR_WARNING("Subspace iteration got Inf or NaN, no low-rank correction on this level.");
            return 0;
         }
      }
      
      if(k > rank)
      {
         PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_DECOMP, BlockSchur( T, Q, wr, wi));
         std::vector<int> first;
         for(i = 0 ; i < k ; i += BlockIsPair( wi, i, k) ? 2 : 1)
         {
            first.push_back(i);
         }
         std::stable_sort( first.begin(), first.end(), [&](int x, int y) { return BlockEigAbs( wr, wi, x) > BlockEigAbs( wr, wi, y); });
         vector_int select;
         select.Setup( k, true);
         for(i = 0 ; i < (int)first.size() && nsel < rank ; i ++)
         {
            int nc = BlockIsPair( wi, first[i], k) ? 2 : 1;
            for(j = 0 ; j < nc ; j ++)
            {
               select[first[i]+j] = 1;
            }
            nsel += nc;
         }
         PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_DECOMP, BlockOrdSchur( T, Q, wr, wi, select));
         if(n > 0)
         {
            DenseMatrixClass<DataType> Vk, Q1;
            Vk.SetupPtr( V, 0, 0, n, k);
            Q1.SetupPtr( Q, 0, 0, k, nsel);
            V1.Setup( n, nsel, kMemoryHost, false);
            DenseMatrixMatMat( one, Vk, 'N', Q1, 'N', zero, V1);
            for(j = 0 ; j < nsel ; j ++)
            {
               std::copy( &V1(0, j), &V1(0, j) + n, V.GetData() + (size_t)j*ldv);
            }
            E.Setup( n, nsel, kMemoryHost, true);
            DenseMatrixMatMat( one, W, 'N', Q1, 'N', zero, E);
         }
      }
      else
      {
         nsel = k;
         E = std::move(W);
      }
      if(n > 0)
      {
         DenseMatrixClass<DataType> Vs, Ts;
         Vs.SetupPtr( V, 0, 0, n, nsel);
         Ts.SetupPtr( T, 0, 0, nsel, nsel);
         DenseMatrixMatMat( mone, Vs, 'N', Ts, 'N', one, E);
      }
      
      H.Fill(zero);
      for(j = 0 ; j < nsel ; j ++)
      {
         for(i = 0 ; i < nsel ; i ++)
         {
            H(i, j) = T(i, j);
         }
      }
      return nsel;
   }
   
   /*------------------------------------------------------------------------
    * 3: Low-rank setup of one level
    *------------------------------------------------------------------------*/
   
   template <class MatrixType, class VectorType, typename DataType>
   int ParallelGemslrClass<MatrixType, VectorType, DataType>::SetupLowRankBlock( VectorType &x, VectorType &rhs, int level, int option, int lr_option)
   {
      typedef typename std::conditional<PargemslrIsDoublePrecision<DataType>::value, double, float>::type RealDataType;
      
      const int p = this->_gemslr_setups._level_setups._lr_block_size_setup;
      if(p <= 1 || this->_location != kMemoryHost)
      {
         return -1;
      }
      
      int               n, rank, rank2, m, maxits, maxsteps, ncol, err, i;
      long int          n_global;
      RealDataType      ar_fact, lr_fact, tol_eig, tr_fact = pargemslr_global::_tr_factor;
      
      ParallelGemslrLevelClass< MatrixType, VectorType, DataType> &level_str = (level < 0) ? this->_lev_A[0] : this->_levs_v[level];
      GemslrSetupStruct<DataType>  &setups = this->_gemslr_setups;
      
      if(level >= 0)
      {
         n = level_str._E_mat.GetNumRowsLocal();
         n_global = level_str._E_mat.GetNumRowsGlobal();
      }
      else
      {
         n = this->_matrix->GetNumRowsLocal();
         n_global = this->_matrix->GetNumRowsGlobal();
      }
      
      if(level == 0)
      {
         ar_fact = setups._level_setups._lr_arnoldi_factor1_setup;
         lr_fact = setups._level_setups._lr_rank_factor1_setup;
         rank    = setups._level_setups._lr_rank1_setup;
         maxits  = setups._level_setups._lr_maxits1_setup;
         tol_eig = setups._level_setups._lr_tol_eig1_setup;
      }
      else if(level == -1)
      {
         ar_fact = setups._level_setups._lr_arnoldi_factorA_setup;
         lr_fact = setups._level_setups._lr_rank_factorA_setup;
         rank    = setups._level_setups._lr_rankA_setup;
         maxits  = setups._level_setups._lr_maxitsA_setup;
         tol_eig = setups._level_setups._lr_tol_eigA_setup;
      }
      else
      {
         ar_fact = setups._level_setups._lr_arnoldi_factor2_setup;
         lr_fact = setups._level_setups._lr_rank_factor2_setup;
         rank    = setups._level_setups._lr_rank2_setup;
         maxits  = setups._level_setups._lr_maxits2_setup;
         tol_eig = setups._level_setups._lr_tol_eig2_setup;
      }
      
      /* same basis size as the single-vector versions */
      const bool subspace = lr_option == kGemslrLowrankSubspaceIteration;
      rank2 = PargemslrMax( (int)(rank * lr_fact), rank);
      if(subspace)
      {
         rank2    = (int)PargemslrMin( (long int)rank2, n_global);
         rank     = PargemslrMin( rank, rank2);
         m        = rank2;
         maxsteps = m;
         ncol     = m;
      }
      else
      {
         m = PargemslrMax( (int)(rank2 * ar_fact), rank2);
         if(lr_option == kGemslrLowrankNoRestart)
         {
            maxits = 1;
         }
         maxsteps = maxits > 1 ? (int)(m + m * tr_fact) : m;
         ncol     = maxsteps + 2*p + 1;
      }
      if(rank <= 0 || maxits <= 0 || n_global < (long int)ncol)
      {
         /* a small level, leave it to the single-vector versions */
         return -1;
      }
      
      DenseMatrixClass<DataType> V, H, E;
      VectorType                 v;
      err = V.Setup( n, ncol, kMemoryHost, true);
      err = this->AgreeOnError( err ? err : H.Setup( ncol, ncol, kMemoryHost, true));
      if(err != PARGEMSLR_SUCCESS)
      {
         return -err;
      }
      level_str._EBFC.SetupVectorPtrStr(v);
      
      /* the first vector as in the single-vector versions, the others random */
      int np, myid;
      MPI_Comm comm;
      this->_matrix->GetMpiInfo( np, myid, comm);
      pargemslr_global::_mersenne_twister_engine.seed(myid);
      const int nstart = subspace ? m : p;
      for(i = 0 ; i < nstart ; i ++)
      {
         v.UpdatePtr( V.GetData() + (size_t)i*V.GetLeadingDimension(), kMemoryHost);
         if(i > 0 || setups._level_setups._lr_rand_init_setup)
         {
            v.Rand();
         }
         else
         {
            v.Fill( DataType(1.0) );
         }
      }
      
      if(subspace)
      {
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_ARNOLDI, m = BlockSubspaceIteration<VectorType>( level_str._EBFC, p, m, maxits, rank,
                                 RealDataType(pargemslr_global::_orth_tol), V, H, E));
      }
      else
      {
         PARGEMSLR_TIME_CALL( comm, PARGEMSLR_BUILDTIME_ARNOLDI, m = BlockArnoldiThickRestart<VectorType>( level_str._EBFC, p, m, maxits, rank2, rank, tr_fact, tol_eig,
                                 RealDataType(pargemslr_global::_orth_tol), lr_option == kGemslrLowrankNoRestart, maxsteps, V, H, E));
      }
      
      PARGEMSLR_LOCAL_TIME_CALL( PARGEMSLR_BUILDTIME_BUILD_RES, err = this->SetupLowRankBuildLowRank( x, rhs, V, H, m, m, level, option));
      
      /* The correction above is (I - W*H*W')^{-1} - I = W*R*W'. With G*W = W*H + E at hand, use G ~ G*W*W' instead:
       * (I - G*W*W')^{-1} - I = G*W*(I-H)^{-1}*W' = (W*R + E*(R+I))*W', same storage, exact when E = 0. */
      if(err > 0 && n > 0)
      {
         DataType                      sign = (option == kGemslrGlobalPrecondESMSLR && level == 0) ? DataType(-1.0) : DataType(1.0);
         DenseMatrixClass<DataType>    R;
         R.Setup( err, err, kMemoryHost, true);
         for(int j = 0 ; j < err ; j ++)
         {
            for(i = 0 ; i < err ; i ++)
            {
               R(i, j) = level_str._Hk(i, j);
            }
            R(j, j) += DataType(1.0);
         }
         DenseMatrixMatMat( sign, E, 'N', R, 'N', DataType(1.0), level_str._WHk);
      }
      
      return err;
   }
   
#define PARGEMSLR_GEMSLR_BLOCK_INSTANTIATE( CLASS, T) \
   template int CLASS::SolveBMultiRhs( int nrhs, T *x, int ldx, T *rhs, int ldrhs, int level); \
   template int CLASS::SolveLevelGemslrMultiRhs( int nrhs, T *x_out, int nx, int ldx, T *rhs_in, int ldrhs, int level); \
   template int CLASS::ApplyLowRankMultiRhs( int nrhs, T *z, int n, int ldz, int level); \
   template int CLASS::CMatVecMultiRhs( int level, int nrhs, const T &alpha, T *x, int nx, int ldx, T *y, int ldy); \
   template int CLASS::EBFCMatMat( int level, int nrhs, T *x, int ldx, T *y, int ldy); \
   template int CLASS::SetupLowRankBlock( ParallelVectorClass<T> &x, ParallelVectorClass<T> &rhs, int level, int option, int lr_option);
   
   PARGEMSLR_GEMSLR_BLOCK_INSTANTIATE( precond_gemslr_csr_par_float, float)
   PARGEMSLR_GEMSLR_BLOCK_INSTANTIATE( precond_gemslr_csr_par_double, double)
   PARGEMSLR_GEMSLR_BLOCK_INSTANTIATE( precond_gemslr_csr_par_complexs, complexs)
   PARGEMSLR_GEMSLR_BLOCK_INSTANTIATE( precond_gemslr_csr_par_complexd, complexd)
}
