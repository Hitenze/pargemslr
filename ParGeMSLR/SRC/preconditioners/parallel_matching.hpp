#ifndef PARGEMSLR_PARALLEL_MATCHING_H
#define PARGEMSLR_PARALLEL_MATCHING_H

/**
 * @file parallel_matching.hpp
 * @brief Column matching of a distributed matrix, see utils/column_matching.hpp.
 */

#include <vector>
#include "../utils/parallel.hpp"
#include "../utils/utils.hpp"
#include "../vectors/parallel_vector.hpp"
#include "../matrices/parallel_csr_matrix.hpp"

namespace pargemslr
{
   /**
    * @brief   Column matching before a parallel preconditioner.
    * @details kMatchingNo: off (default) \n
    *          kMatchingPermute: permute the columns so that large entries are on the diagonal \n
    *          kMatchingScale: permute, and scale the rows and columns by powers of 2 so that the diagonal is about
    *          1 and no entry is larger than about 1
    */
   enum MatchingOptionEnum
   {
      kMatchingNo,
      kMatchingPermute,
      kMatchingScale
   };
   
   /**
    * @brief   Holds M = R*A(:,q)*C, and turns a solve with M into a solve with A: x(q) = C*M^{-1}*R*b.
    * @details The matching is computed on rank 0, which needs the pattern and the absolute values of the whole
    *          matrix, and all ranks keep q during the setup.
    */
   template <class MatrixType, class VectorType, typename DataType>
   class ParallelMatchingClass
   {
   private:
      
      int                  _option;
      bool                 _active;
      bool                 _inside;
      
      /** M */
      MatrixType           _matrix;
      
      /** row i has its single entry in the column of M that belongs to unknown i */
      MatrixType           _permutation;
      
      /** exponents for the local rows and the local unknowns, empty without scaling */
      std::vector<int>     _row_scale;
      std::vector<int>     _col_scale;
      
      VectorType           _sol;
      VectorType           _rhs;
      
   public:
      
      ParallelMatchingClass() : _option(kMatchingNo), _active(false), _inside(false) {}
      
      /**
       * @brief   While this object exists, a matrix pointer points to M. Nothing happens if the matching is not active.
       */
      class GuardClass
      {
      private:
         ParallelMatchingClass   &_matching;
         MatrixType              *&_pointer;
         MatrixType              *_saved;
         bool                    _swapped;
      public:
         GuardClass(ParallelMatchingClass &matching, MatrixType *&pointer) : _matching(matching), _pointer(pointer), _saved(pointer),
                                                                              _swapped(matching._active && !matching._inside)
         {
            if(this->_swapped)
            {
               this->_pointer = &matching._matrix;
               matching._inside = true;
            }
         }
         GuardClass(const GuardClass &) = delete;
         GuardClass &operator=(const GuardClass &) = delete;
         ~GuardClass()
         {
            if(this->_swapped)
            {
               this->_pointer = this->_saved;
               this->_matching._inside = false;
            }
         }
      };
      
      /**
       * @brief   Free the data, and turn the option off.
       * @return     Return error message.
       */
      int         Clear();
      
      /**
       * @brief   Compute the matching and M. Collective. Not active afterwards if the option is off, or if there is
       *          nothing to permute or scale.
       * @param   [in]   A The matrix, on the host.
       * @param   [in]   print_option Rank 0 prints the size of the matching if positive.
       * @return     Return error message.
       */
      int         Setup(MatrixType &A, int print_option);
      
      void        SetOption(int option) { this->_option = option; }
      int         GetOption() const { return this->_option; }
      
      /**
       * @brief   True if a solve with A has to go through BeginSolve and EndSolve.
       */
      bool        NeedsTransform() const { return this->_active && !this->_inside; }
      
      /**
       * @brief   Get R*rhs.
       */
      VectorType& BeginSolve(VectorType &rhs);
      
      /**
       * @brief   The vector for the solution of the system with M.
       */
      VectorType& GetSolution() { return this->_sol; }
      
      /**
       * @brief   Turn the solution with M into the one with A.
       */
      int         EndSolve(VectorType &x);
   };
   
   typedef ParallelMatchingClass<ParallelCsrMatrixClass<float>, ParallelVectorClass<float>, float>          matching_csr_par_float;
   typedef ParallelMatchingClass<ParallelCsrMatrixClass<double>, ParallelVectorClass<double>, double>       matching_csr_par_double;
   typedef ParallelMatchingClass<ParallelCsrMatrixClass<complexs>, ParallelVectorClass<complexs>, complexs> matching_csr_par_complexs;
   typedef ParallelMatchingClass<ParallelCsrMatrixClass<complexd>, ParallelVectorClass<complexd>, complexd> matching_csr_par_complexd;
}

#endif
