#ifndef PARGEMSLR_ILU_DDPQ_H
#define PARGEMSLR_ILU_DDPQ_H

/**
 * @file ilu_ddpq.hpp
 * @brief Multilevel ILUT with the ddPQ ordering, for local blocks with small or zero diagonal entries.
 * @details Each level finds rows and columns that give a diagonally dominant leading block (see utils/ddpq.hpp),
 *          factors this block, and goes on with the Schur complement of the others. The last level is an ILUT with
 *          column pivoting. The factors of all levels are put together, so that A(p,q) ~ L*(D^{-1}+U) and the
 *          solve is the same as with ILUT. It follows
 *          - Y. Saad, "Multilevel ILU with reorderings for diagonal dominance", SIAM J. Sci. Comput. 27(3),
 *            1032-1057, 2005.
 *          - Y. Saad and B. Suchomel, "ARMS: an algebraic recursive multilevel solver for general sparse linear
 *            systems", Numer. Linear Algebra Appl. 9(5), 359-378, 2002.
 *          - Y. Saad, "Iterative Methods for Sparse Linear Systems", 2nd ed., SIAM, 2003, sect. 10.4. (ILUT, ILUTP)
 */

#include <vector>
#include "../utils/utils.hpp"

namespace pargemslr
{

   /** @brief Tolerance of the ddPQ ordering, see DdpqOrder. */
#define PARGEMSLR_ILU_DDPQ_TOL            0.1

   /** @brief Largest number of ddPQ levels before the last one. */
#define PARGEMSLR_ILU_DDPQ_MAX_LEVELS     20

   /** @brief A Schur complement of at most this size is the last level. */
#define PARGEMSLR_ILU_DDPQ_LAST_SIZE      50

   /** @brief So is one where ddPQ takes less than this share of the rows. */
#define PARGEMSLR_ILU_DDPQ_MIN_RATIO      0.05

   /**
    * @brief   Statistics of one ddPQ ILUT factorization.
    */
   struct IluDdpqStats
   {
      std::vector<int>  _level_sizes;     /**< size of the leading block on each level, the last level included */
      int               _small_pivots;    /**< pivots that were too small and replaced */
      int               _zero_rows;       /**< empty or all-zero rows of A, they get a unit pivot */
   };

   /**
    * @brief   Multilevel ILUT with the ddPQ ordering of a square CSR matrix on the host.
    * @param [in]  n          Size of the matrix.
    * @param [in]  A_i        CSR row pointer.
    * @param [in]  A_j        CSR column indices, repeated entries are added up.
    * @param [in]  A_a        CSR values.
    * @param [in]  tol        Drop fill-in below tol times the average entry of its row, 0 keeps all.
    * @param [in]  lfil       Largest number of entries in each row of L and of U.
    * @param [in]  diag_add   Value added to each diagonal entry of A.
    * @param [out] p          Row permutation, new row k is old row p[k].
    * @param [out] q          Column permutation, new column k is old column q[k].
    * @param [out] L_i        Row pointer of the strict lower part of L.
    * @param [out] L_j        Column indices of L.
    * @param [out] L_a        Values of L.
    * @param [out] D          Inverse pivots.
    * @param [out] U_i        Row pointer of the strict upper part of U.
    * @param [out] U_j        Column indices of U.
    * @param [out] U_a        Values of U.
    * @param [out] stats      Statistics.
    * @return      PARGEMSLR_SUCCESS or an error code.
    */
   template <typename T>
   int IluDdpqFactorHost( int n, const int *A_i, const int *A_j, const T *A_a, double tol, int lfil, T diag_add,
                           std::vector<int> &p, std::vector<int> &q, std::vector<int> &L_i, std::vector<int> &L_j, std::vector<T> &L_a,
                           std::vector<T> &D, std::vector<int> &U_i, std::vector<int> &U_j, std::vector<T> &U_a, IluDdpqStats &stats);

}

#endif
