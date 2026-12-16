#ifndef PARGEMSLR_ILU_SUPERNODAL_H
#define PARGEMSLR_ILU_SUPERNODAL_H

/**
 * @file ilu_supernodal.hpp
 * @brief Supernodal threshold ILU for the local B blocks at small drop tolerance.
 * @details Nested dissection of A+A^T (METIS_NodeND), elimination tree and postorder (Liu 1986, 1990),
 *          column counts (Gilbert, Ng and Peyton 1994; Davis 2006, ch. 4), relaxed supernodes
 *          (Ashcraft and Grimes 1989), multifrontal LU without pivoting (Duff and Reid 1983; Liu 1992).
 *          Dropping follows the supernodal ILUTP of Li and Shao (2011): whole fill rows of L and
 *          columns of U are dropped; entries of A are always kept. Written from these papers; no
 *          third-party code. Output layout matches ILUT in IluClass: A(p,p) ~ L*(D^{-1}+U), new index
 *          k is old index p[k].
 */

#include <vector>
#include "../utils/utils.hpp"

/* pivot used for an empty or all-zero row (ILUT and supernodal ILU) */
#ifndef PARGEMSLR_ILU_ZERO_ROW_PIVOT
#define PARGEMSLR_ILU_ZERO_ROW_PIVOT 1.0
#endif

namespace pargemslr
{

   /** @brief Returned when the complete factors exceed max_avg_row_nnz per row; no numeric factorization was done. */
#define PARGEMSLR_ILU_SUPERNODAL_DECLINED 1

   /**
    * @brief   Statistics of one supernodal ILU factorization.
    */
   struct IluSupernodalStats
   {
      int         _nsupernodes;
      int         _max_front;
      long int    _nnz_L;
      long int    _nnz_U;
      long int    _dropped_rows;
      long int    _dropped_cols;
      int         _small_pivots;
      long int    _nnz_symbolic;
      long int    _nnz_given_order;
      double      _flops;
      double      _t_order;
      double      _t_symbolic;
      double      _t_numeric;
   };

   /**
    * @brief   Supernodal threshold ILU of a square CSR matrix on the host.
    * @param [in]  n          Size of the matrix.
    * @param [in]  A_i        CSR row pointer.
    * @param [in]  A_j        CSR column indices.
    * @param [in]  A_a        CSR values.
    * @param [in]  tol        Relative drop tolerance (0 gives complete LU).
    * @param [in]  diag_add   Optional value added to each diagonal entry (length n, may be NULL).
    * @param [in]  max_avg_row_nnz  If > 0, return PARGEMSLR_ILU_SUPERNODAL_DECLINED when the complete
    *                         factors have more nonzeros per row than this (checked after the symbolic
    *                         analysis), or more than 50 times this in the given order (checked first).
    * @param [out] perm       The permutation (new index k is old index perm[k]).
    * @param [out] L_i        Row pointer of the strict lower part of L.
    * @param [out] L_j        Column indices of L.
    * @param [out] L_a        Values of L.
    * @param [out] D          Inverse pivots.
    * @param [out] U_i        Row pointer of the strict upper part of U.
    * @param [out] U_j        Column indices of U.
    * @param [out] U_a        Values of U.
    * @param [out] stats      Statistics.
    * @param [in]  check_after_symbolic  If false, only the given-order check is done.
    * @return      PARGEMSLR_SUCCESS or an error code.
    */
   template <typename T>
   int IluSupernodalFactorHost( int n, const int *A_i, const int *A_j, const T *A_a, double tol, const T *diag_add, double max_avg_row_nnz,
                                 std::vector<int> &perm, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<T> &L_a,
                                 std::vector<T> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<T> &U_a,
                                 IluSupernodalStats &stats, bool check_after_symbolic = true);

}

#endif
