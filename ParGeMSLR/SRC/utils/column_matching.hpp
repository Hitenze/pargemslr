#ifndef PARGEMSLR_COLUMN_MATCHING_H
#define PARGEMSLR_COLUMN_MATCHING_H

/**
 * @file column_matching.hpp
 * @brief Maximum product matching: a column permutation that puts large entries on the diagonal.
 * @details Independent implementation written from the published algorithms; no HSL (MC64), SuperLU or
 *          SuiteSparse code was used.
 *          - I. S. Duff and J. Koster, "On algorithms for permuting large entries to the diagonal of a sparse
 *            matrix", SIAM J. Matrix Anal. Appl. 22(4), 973-996, 2001. (the matching as a sparse assignment
 *            problem, scaling factors from the dual variables)
 *          - R. Jonker and A. Volgenant, "A shortest augmenting path algorithm for dense and sparse linear
 *            assignment problems", Computing 38, 325-340, 1987.
 *          - I. S. Duff and J. Koster, "The design and use of algorithms for permuting large entries to the
 *            diagonal of sparse matrices", SIAM J. Matrix Anal. Appl. 20(4), 889-901, 1999.
 */

#include <vector>

namespace pargemslr
{
   /**
    * @brief   Match every row with a column so that the product of the matched |a_ij| is the largest possible.
    * @details Zero, infinite and NaN entries are ignored. If no full matching exists, as many rows as
    *          possible are matched (the product is then large, not always the largest), and the other rows get
    *          the free columns, their own one if it is free. Ties prefer the diagonal, so a matrix whose
    *          diagonal is already the best choice gives the unit permutation if the diagonal is also the
    *          largest entry of its rows and columns.
    * @param [in]  n          Matrix size.
    * @param [in]  A_i        Row pointer.
    * @param [in]  A_j        Column indices.
    * @param [in]  A_a        Values.
    * @param [out] qperm      Size n, column qperm[i] of A is matched with row i, so A(:,qperm) has the matched
    *                         entries on its diagonal.
    * @param [out] row_scale  Size n if not NULL, exponents r of the row scaling 2^r.
    * @param [out] col_scale  Size n if not NULL, exponents c of the column scaling 2^c, in the numbering of A.
    *                         |2^r[i] a_ij 2^c[j]| <= 2 (up to rounding), and between 1/2 and 2 for matched entries.
    *                         The same for A and its transpose, so a symmetric matrix gets a symmetric scaling.
    * @return      The number of matched rows, n if A is structurally nonsingular.
    */
   template <typename T>
   int MaxProductMatchingHost( int n, const int *A_i, const int *A_j, const T *A_a, std::vector<int> &qperm,
                                 std::vector<int> *row_scale, std::vector<int> *col_scale);
}

#endif
