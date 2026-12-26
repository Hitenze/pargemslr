/**
 * @file pargemslr_c.cpp
 * @brief C interface of the parallel GeMSLR preconditioner.
 */

#include "../../INC/pargemslr_c.h"
#include "../../INC/pargemslr.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <strings.h>
#include <utility>
#include <vector>

using namespace pargemslr;

namespace
{
   /*------------------------
    * Options
    *------------------------*/

   struct OptionValue
   {
      const char *name;
      int         value;
   };

   enum OptionKind { kOptionInt, kOptionReal, kOptionEnum };

   struct OptionEntry
   {
      const char        *name;
      OptionKind         kind;
      double             min_value;
      const OptionValue *values;   /* for kOptionEnum */
      const char        *range;    /* the accepted values */
      int                slots[8]; /* positions in the parameter array, ends with -1 */
      const char        *help;
   };

   const OptionValue kGlobalPrecondValues[] = {
      {"BJ", kGemslrGlobalPrecondBJ}, {"ESCHUR", kGemslrGlobalPrecondESMSLR},
      {"GEMSLR", kGemslrGlobalPrecondGeMSLR}, {"PSLR", kGemslrGlobalPrecondPSLR}, {NULL, 0}};
   const OptionValue kBSolveValues[] = {
      {"ILUT", kGemslrBSolveILUT}, {"ILUK", kGemslrBSolveILUK}, {"GEMSLR", kGemslrBSolveGemslr}, {NULL, 0}};
   const OptionValue kCSolveValues[] = {
      {"ILUT", kGemslrCSolveILUT}, {"ILUK", kGemslrCSolveILUK},
      {"BJILUT", kGemslrCSolveBJILUT}, {"BJILUK", kGemslrCSolveBJILUK},
      {"BJILUT2", kGemslrCSolveBJILUT2}, {"BJILUK2", kGemslrCSolveBJILUK2}, {NULL, 0}};
   const OptionValue kPartitionValues[] = {
      {"ND", kGemslrPartitionND}, {"RKWAY", kGemslrPartitionRKway}, {NULL, 0}};
   const OptionValue kPermValues[] = {
      {"NO", kIluReorderingNo}, {"RCM", kIluReorderingRcm}, {"AMD", kIluReorderingAmd},
      {"ND", kIluReorderingNd}, {"DDPQ", kIluReorderingDdpq}, {NULL, 0}};
   const OptionValue kLowRankValues[] = {
      {"STD", kGemslrLowrankNoRestart}, {"TR", kGemslrLowrankThickRestart},
      {"SUB", kGemslrLowrankSubspaceIteration}, {NULL, 0}};
   const OptionValue kGlobalSolveValues[] = {
      {"LU", kGemslrLUSolve}, {"U", kGemslrUSolve}, {"MUL", kGemslrMulSolve}, {NULL, 0}};
   const OptionValue kSmootherValues[] = {
      {"MILU", kGemslrBSmoothBMILU}, {"ILU", kGemslrBSmoothBILU}, {NULL, 0}};
   const OptionValue kMatchingValues[] = {
      {"0", kMatchingNo}, {"1", kMatchingPermute}, {"2", kMatchingScale}, {NULL, 0}};
   const OptionValue kSupernodalValues[] = {
      {"DEFAULT", -1}, {"AUTO", kIluSupernodalAuto}, {"NEVER", kIluSupernodalNever},
      {"ALWAYS", kIluSupernodalAlways}, {NULL, 0}};
   const OptionValue kBoolValues[] = {
      {"0", 0}, {"1", 1}, {"false", 0}, {"true", 1}, {"no", 0}, {"yes", 1}, {NULL, 0}};

#define SLOT(name)      PARGEMSLR_IO_##name
#define SLOT_BOTH(name) PARGEMSLR_IO_##name##_GLOBAL, PARGEMSLR_IO_##name##_LOCAL

   const double kNoMin = -HUGE_VAL;

   /* names follow the "inputs" file */
   const OptionEntry kOptions[] = {
      {"global_precond", kOptionEnum, 0, kGlobalPrecondValues, "BJ, ESCHUR, GEMSLR, PSLR",
         {SLOT(PRECOND_GLOBAL_PRECOND), -1}, "global preconditioner"},
      {"use_global_partition", kOptionEnum, 0, kBoolValues, "0, 1",
         {SLOT(PREPOSS_GLOBAL_PARTITION), -1}, "partition the whole matrix on the top level"},
      {"b_precond_top", kOptionEnum, 0, kBSolveValues, "ILUT, ILUK, GEMSLR",
         {SLOT(PRECOND_LOCAL_REPCOND1), -1}, "solver of the B blocks on the top levels"},
      {"b_precond_top_levels", kOptionInt, 0, NULL, ">= 0",
         {SLOT(PRECOND_LOCAL_REPCOND1_LEVEL), -1}, "number of levels that use b_precond_top"},
      {"b_precond_lower", kOptionEnum, 0, kBSolveValues, "ILUT, ILUK, GEMSLR",
         {SLOT(PRECOND_LOCAL_REPCOND2), -1}, "solver of the B blocks on the other levels"},
      {"c_precond", kOptionEnum, 0, kCSolveValues, "ILUT, ILUK, BJILUT, BJILUK, BJILUT2, BJILUK2",
         {SLOT(PRECOND_LOCAL_REPCOND3), -1}, "solver of the last C block"},
      {"c_iter", kOptionInt, 0, NULL, ">= 0",
         {SLOT(POLY_ORDER), -1}, "iterations on the last level for BJILUT2 and BJILUK2"},
      {"nlev_global", kOptionInt, 1, NULL, ">= 1",
         {SLOT(PREPOSS_NLEV_GLOBAL), -1}, "number of levels"},
      {"nlev_local", kOptionInt, 1, NULL, ">= 1",
         {SLOT(PREPOSS_NLEV_LOCAL), -1}, "number of levels of the local GeMSLR"},
      {"ncomp_global", kOptionInt, 1, NULL, ">= 1",
         {SLOT(PREPOSS_NCOMP_GLOBAL), -1}, "number of subdomains"},
      {"ncomp_local", kOptionInt, 1, NULL, ">= 1",
         {SLOT(PREPOSS_NCOMP_LOCAL), -1}, "number of subdomains of the local GeMSLR"},
      {"global_partition_option", kOptionEnum, 0, kPartitionValues, "ND, RKWAY",
         {SLOT(PREPOSS_PARTITION_GLOBAL), -1}, "partitioning algorithm"},
      {"local_partition_option", kOptionEnum, 0, kPartitionValues, "ND, RKWAY",
         {SLOT(PREPOSS_PARTITION_LOCAL), -1}, "partitioning algorithm of the local GeMSLR"},
      {"ilu_droptol", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_DROPTOL_B), SLOT_BOTH(ILU_DROPTOL_EF), SLOT_BOTH(ILU_DROPTOL_S), SLOT_BOTH(ILU_DROPTOL_C)},
         "ILUT drop tolerance of all blocks"},
      {"ilu_droptol_b", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_DROPTOL_B), -1}, "ILUT drop tolerance of the B blocks"},
      {"ilu_droptol_ef", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_DROPTOL_EF), -1}, "partial ILUT drop tolerance of the E and F blocks"},
      {"ilu_droptol_s", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_DROPTOL_S), -1}, "partial ILUT drop tolerance of the Schur complement"},
      {"ilu_droptol_c", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_DROPTOL_C), -1}, "ILUT drop tolerance of the last C block"},
      {"ilu_max_row_nnz", kOptionInt, 1, NULL, ">= 1",
         {SLOT_BOTH(ILU_ROWNNZ_B), SLOT_BOTH(ILU_ROWNNZ_S), SLOT_BOTH(ILU_ROWNNZ_C), -1},
         "ILUT maximum nonzeros per row of all blocks"},
      {"ilu_max_row_nnz_b", kOptionInt, 1, NULL, ">= 1",
         {SLOT_BOTH(ILU_ROWNNZ_B), -1}, "ILUT maximum nonzeros per row of the B blocks"},
      {"ilu_max_row_nnz_s", kOptionInt, 1, NULL, ">= 1",
         {SLOT_BOTH(ILU_ROWNNZ_S), -1}, "partial ILUT maximum nonzeros per row of the Schur complement"},
      {"ilu_max_row_nnz_c", kOptionInt, 1, NULL, ">= 1",
         {SLOT_BOTH(ILU_ROWNNZ_C), -1}, "ILUT maximum nonzeros per row of the last C block"},
      {"ilu_lfil", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_LFIL_B), SLOT_BOTH(ILU_LFIL_C), -1}, "ILUK level of fill of all blocks"},
      {"ilu_lfil_b", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_LFIL_B), -1}, "ILUK level of fill of the B blocks"},
      {"ilu_lfil_c", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(ILU_LFIL_C), -1}, "ILUK level of fill of the last C block"},
      {"ilu_perm_option", kOptionEnum, 0, kPermValues, "NO, RCM, AMD, ND, DDPQ",
         {SLOT_BOTH(ILU_PERM_OPTION), -1}, "ILU reordering"},
      {"lr_arnoldi_option1", kOptionEnum, 0, kLowRankValues, "STD, TR, SUB",
         {SLOT_BOTH(LR_ARNOLDI_OPTION1), -1}, "low-rank algorithm on the top level"},
      {"lr_arnoldi_option2", kOptionEnum, 0, kLowRankValues, "STD, TR, SUB",
         {SLOT_BOTH(LR_ARNOLDI_OPTION2), -1}, "low-rank algorithm on the other levels"},
      {"lr_rank1", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_RANK1), -1}, "rank of the low-rank correction on the top level"},
      {"lr_rank2", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_RANK2), -1}, "rank of the low-rank correction on the other levels"},
      {"lr_tol_eig1", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_TOL_EIG1), -1}, "eigenvalue tolerance on the top level"},
      {"lr_tol_eig2", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_TOL_EIG2), -1}, "eigenvalue tolerance on the other levels"},
      {"lr_rank_factor1", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_RANK_FACTOR1), -1}, "computed over kept eigenvalues on the top level"},
      {"lr_rank_factor2", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_RANK_FACTOR2), -1}, "computed over kept eigenvalues on the other levels"},
      {"lr_arnoldi_factor1", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_ARNOLDI_FACTOR1), -1}, "Arnoldi steps over rank on the top level"},
      {"lr_arnoldi_factor2", kOptionReal, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_ARNOLDI_FACTOR2), -1}, "Arnoldi steps over rank on the other levels"},
      {"lr_maxits1", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_MAXITS1), -1}, "maximum restarts on the top level"},
      {"lr_maxits2", kOptionInt, 0, NULL, ">= 0",
         {SLOT_BOTH(LR_MAXITS2), -1}, "maximum restarts on the other levels"},
      {"lr_arnoldi_option_a", kOptionEnum, 0, kLowRankValues, "STD, TR, SUB",
         {SLOT(LR_ARNOLDI_OPTIONA), -1}, "low-rank algorithm for the whole matrix"},
      {"lr_rank_a", kOptionInt, 0, NULL, ">= 0",
         {SLOT(LR_RANK_A), -1}, "rank of the low-rank correction for the whole matrix"},
      {"lr_tol_eig_a", kOptionReal, 0, NULL, ">= 0",
         {SLOT(LR_TOL_EIGA), -1}, "eigenvalue tolerance for the whole matrix"},
      {"lr_rank_factor_a", kOptionReal, 0, NULL, ">= 0",
         {SLOT(LR_RANK_FACTORA), -1}, "computed over kept eigenvalues for the whole matrix"},
      {"lr_arnoldi_factor_a", kOptionReal, 0, NULL, ">= 0",
         {SLOT(LR_ARNOLDI_FACTORA), -1}, "Arnoldi steps over rank for the whole matrix"},
      {"lr_maxits_a", kOptionInt, 0, NULL, ">= 0",
         {SLOT(LR_MAXITSA), -1}, "maximum restarts for the whole matrix"},
      {"lr_block_size", kOptionInt, 0, NULL, ">= 0",
         {SLOT(LR_BLOCK_SIZE), -1}, "block size of the low-rank setup, 0 or 1: one vector at a time"},
      {"inner_iteration", kOptionEnum, 0, kBoolValues, "0, 1",
         {SLOT(SCHUR_ENABLE), -1}, "solve the top level Schur complement with FGMRES (needs a flexible outer solver)"},
      {"inner_iter_tol", kOptionReal, 0, NULL, ">= 0",
         {SLOT(SCHUR_ITER_TOL), -1}, "tolerance of the inner FGMRES"},
      {"inner_iter_maxits", kOptionInt, 1, NULL, ">= 1",
         {SLOT(SCHUR_MAXITS), -1}, "maximum iterations of the inner FGMRES"},
      {"matching", kOptionEnum, 0, kMatchingValues, "0, 1, 2",
         {SLOT(ADVANCED_MATCHING), -1}, "large entries on the diagonal: 0 off, 1 permute the columns, 2 permute and scale"},
      {"diag_shift", kOptionEnum, 0, kBoolValues, "0, 1",
         {SLOT(ADVANCED_USE_COMPLEX_SHIFT), -1}, "complex shift in the ILUT, complex matrices only"},
      {"global_solve", kOptionEnum, 0, kGlobalSolveValues, "LU, U, MUL",
         {SLOT(ADVANCED_GLOBAL_SOLVE), -1}, "global solve option"},
      {"residual_correction", kOptionInt, 0, NULL, ">= 0",
         {SLOT(ADVANCED_RESIDUAL_ITERS), -1}, "residual corrections of the B solves"},
      {"gs_option", kOptionInt, 0, NULL, "0 (CGS-2), 1 (MGS)",
         {SLOT(ADVANCED_GRAM_SCHMIDT), -1}, "Gram-Schmidt option of the Arnoldi process"},
      {"b_smoother", kOptionEnum, 0, kSmootherValues, "MILU, ILU",
         {SLOT(PRECOND_LOCAL_SMOOTHER1), -1}, "smoother of the B blocks for the multiplicative solve"},
      {"print_level", kOptionInt, 0, NULL, "0, 1, 2",
         {SLOT(GENERAL_PRINT_LEVEL), -1}, "print level"},
      {"ilu_supernodal", kOptionEnum, 0, kSupernodalValues, "DEFAULT, AUTO, NEVER, ALWAYS",
         {SLOT_BOTH(ILU_SUPERNODAL_OPTION), -1}, "supernodal ILU for ILUT"},
      {"ilu_supernodal_tol", kOptionReal, kNoMin, NULL, "negative: library default",
         {SLOT_BOTH(ILU_SUPERNODAL_DROPTOL), -1}, "AUTO: use the supernodal ILU below this drop tolerance"},
      {"ilu_supernodal_ratio", kOptionReal, kNoMin, NULL, "negative: library default",
         {SLOT_BOTH(ILU_SUPERNODAL_FILL_RATIO), -1}, "AUTO: fill ratio of the switch"},
      {"ilu_supernodal_fallback", kOptionReal, kNoMin, NULL, "0, 1, negative: library default",
         {SLOT_BOTH(ILU_SUPERNODAL_FALLBACK), -1}, "AUTO: allow the fallback to ILUT after the symbolic analysis"}
   };

#undef SLOT
#undef SLOT_BOTH

   const int kNumOptions = (int)(sizeof(kOptions) / sizeof(kOptions[0]));

   const OptionEntry* FindOption(const char *name)
   {
      for(int i = 0 ; i < kNumOptions ; i ++)
      {
         if(!strcasecmp(kOptions[i].name, name))
         {
            return &kOptions[i];
         }
      }
      return NULL;
   }

   bool ParseNumber(const char *str, double &value)
   {
      char *end;
      if(*str == '\0')
      {
         return false;
      }
      value = strtod(str, &end);
      return *end == '\0' && std::isfinite(value);
   }

   bool ParseOption(const OptionEntry &option, const char *str, double *params)
   {
      double value = 0.0;
      if(option.kind == kOptionEnum)
      {
         const OptionValue *entry = option.values;
         while(entry->name && strcasecmp(entry->name, str))
         {
            entry ++;
         }
         if(!entry->name)
         {
            return false;
         }
         value = entry->value;
      }
      else
      {
         if(!ParseNumber(str, value) || value < option.min_value)
         {
            return false;
         }
         if(option.kind == kOptionInt && (value != std::floor(value) || value > INT_MAX))
         {
            return false;
         }
      }
      for(int i = 0 ; i < 8 && option.slots[i] >= 0 ; i ++)
      {
         params[option.slots[i]] = value;
      }
      return true;
   }

   /* The options on each line of the "inputs" files, NULL: ignored value */
   typedef const char* InputsLine[4];

   const InputsLine kInputsHypre[] = {
      {"global_precond"}, {"use_global_partition"},
      {"b_precond_top"}, {"b_precond_top_levels"}, {"b_precond_lower"}, {"c_precond"}, {"c_iter"},
      {"nlev_global", "nlev_local"}, {"ncomp_global", "ncomp_local"},
      {"global_partition_option"}, {"local_partition_option"},
      {"ilu_droptol_b", "ilu_droptol_ef", "ilu_droptol_s", "ilu_droptol_c"},
      {"ilu_max_row_nnz_b", "ilu_max_row_nnz_s", "ilu_max_row_nnz_c"},
      {"ilu_lfil_b", NULL, "ilu_lfil_c"}, {"ilu_perm_option"},
      {"lr_arnoldi_option1"}, {"lr_arnoldi_option2"},
      {"lr_rank1", "lr_rank2"}, {"lr_tol_eig1", "lr_tol_eig2"}, {"lr_rank_factor1", "lr_rank_factor2"},
      {"lr_arnoldi_factor1", "lr_arnoldi_factor2"}, {"lr_maxits1", "lr_maxits2"},
      {"inner_iteration"}, {"inner_iter_tol"}, {"inner_iter_maxits"},
      {"diag_shift"}, {"global_solve"}, {"residual_correction"}, {"gs_option"}, {"b_smoother"}, {"print_level"},
      {"ilu_supernodal", "ilu_supernodal_tol", "ilu_supernodal_ratio", "ilu_supernodal_fallback"}
   };

   const InputsLine kInputsParallel[] = {
      {"global_precond"}, {"use_global_partition"},
      {"b_precond_top"}, {"b_precond_top_levels"}, {"b_precond_lower"}, {"c_precond"}, {"c_iter"},
      {NULL}, {NULL}, {NULL}, {NULL}, /* kdim, maxits, tol, absolute_tol */
      {"nlev_global", "nlev_local"}, {"ncomp_global", "ncomp_local"},
      {"global_partition_option"}, {"local_partition_option"},
      {"ilu_droptol_b", "ilu_droptol_ef", "ilu_droptol_s", "ilu_droptol_c"},
      {"ilu_max_row_nnz_b", "ilu_max_row_nnz_s", "ilu_max_row_nnz_c"},
      {"ilu_lfil_b", NULL, "ilu_lfil_c"}, {"ilu_perm_option"},
      {"lr_arnoldi_option1"}, {"lr_arnoldi_option2"}, {"lr_arnoldi_option_a"},
      {"lr_rank1", "lr_rank2", "lr_rank_a"}, {"lr_tol_eig1", "lr_tol_eig2", "lr_tol_eig_a"},
      {"lr_rank_factor1", "lr_rank_factor2", "lr_rank_factor_a"},
      {"lr_arnoldi_factor1", "lr_arnoldi_factor2", "lr_arnoldi_factor_a"},
      {"lr_maxits1", "lr_maxits2", "lr_maxits_a"},
      {"inner_iteration"}, {"inner_iter_tol"}, {"inner_iter_maxits"},
      {"diag_shift"}, {"global_solve"}, {NULL}, {NULL}, /* npx npy npz, ndx ndy ndz */
      {"print_level"},
      {"ilu_supernodal", "ilu_supernodal_tol", "ilu_supernodal_ratio", "ilu_supernodal_fallback"}
   };

   /*------------------------
    * Solver
    *------------------------*/

   /* Point the library's global state to this solver, and restore it at the end of the scope */
   class GlobalState
   {
   public:
      GlobalState(MPI_Comm &comm, MPI_Comm &self)
         : _gcomm(parallel_log::_gcomm), _lcomm(parallel_log::_lcomm),
           _gsize(parallel_log::_gsize), _grank(parallel_log::_grank),
           _gram_schmidt(pargemslr_global::_gram_schmidt)
      {
         parallel_log::_gcomm = &comm;
         parallel_log::_lcomm = &self;
         MPI_Comm_size(comm, &parallel_log::_gsize);
         MPI_Comm_rank(comm, &parallel_log::_grank);
      }
      ~GlobalState()
      {
         parallel_log::_gcomm = this->_gcomm;
         parallel_log::_lcomm = this->_lcomm;
         parallel_log::_gsize = this->_gsize;
         parallel_log::_grank = this->_grank;
         pargemslr_global::_gram_schmidt = this->_gram_schmidt;
      }
   private:
      GlobalState(const GlobalState&);
      GlobalState& operator=(const GlobalState&);

      MPI_Comm *_gcomm, *_lcomm;
      int       _gsize, _grank, _gram_schmidt;
   };

   int LibraryLocation(PargemslrLocation location)
   {
      switch(location)
      {
         case PARGEMSLR_C_HOST: return kMemoryHost;
#ifdef PARGEMSLR_CUDA
         case PARGEMSLR_C_DEVICE: return kMemoryDevice;
         case PARGEMSLR_C_UNIFIED: return kMemoryUnified;
#endif
         default: return -1;
      }
   }

   inline bool IsFinite(double value) { return std::isfinite(value); }
   inline bool IsFinite(float value) { return std::isfinite(value); }
   template <typename T>
   inline bool IsFinite(const ComplexValueClass<T> &value)
   {
      return std::isfinite(value.Real()) && std::isfinite(value.Imag());
   }

   /* Copy a CSR block to the host, renumber its columns if new_cols is not empty, sort its rows and check it.
    * Returns NULL or the error. */
   template <typename T>
   const char* CopyBlock(CsrMatrixClass<T> &mat, int nrow, int ncol, const int *mat_i, const int *mat_j,
                         const T *mat_a, const std::vector<int> &new_cols, int location)
   {
      std::vector<int> row_ptr(nrow+1, 0);
      if(mat_i)
      {
         PARGEMSLR_MEMCPY( row_ptr.data(), mat_i, nrow+1, kMemoryHost, location, int);
      }
      else if(nrow > 0)
      {
         return "missing row pointer";
      }
      if(row_ptr[0] != 0)
      {
         return "the row pointer does not start with 0";
      }
      for(int i = 0 ; i < nrow ; i ++)
      {
         if(row_ptr[i+1] < row_ptr[i])
         {
            return "the row pointer is not increasing";
         }
      }
      int nnz = row_ptr[nrow];
      if(nnz > 0 && (!mat_j || !mat_a))
      {
         return "missing column indices or values";
      }

      mat.Setup(nrow, ncol, nnz);
      std::copy(row_ptr.begin(), row_ptr.end(), mat.GetI());
      if(nnz > 0)
      {
         PARGEMSLR_MEMCPY( mat.GetJ(), mat_j, nnz, kMemoryHost, location, int);
         PARGEMSLR_MEMCPY( mat.GetData(), mat_a, nnz, kMemoryHost, location, T);
      }

      int *cols = mat.GetJ();
      T   *vals = mat.GetData();
      std::vector<std::pair<int, T> > row;
      for(int i = 0 ; i < nrow ; i ++)
      {
         int first = row_ptr[i], last = row_ptr[i+1];
         bool sorted = true;
         for(int j = first ; j < last ; j ++)
         {
            if(cols[j] < 0 || cols[j] >= ncol)
            {
               return "column index out of range";
            }
            if(!IsFinite(vals[j]))
            {
               return "the matrix has Inf or NaN";
            }
            if(!new_cols.empty())
            {
               cols[j] = new_cols[cols[j]];
            }
            sorted = sorted && (j == first || cols[j-1] < cols[j]);
         }
         if(sorted)
         {
            continue;
         }
         row.clear();
         for(int j = first ; j < last ; j ++)
         {
            row.push_back(std::make_pair(cols[j], vals[j]));
         }
         std::sort(row.begin(), row.end(),
                   [](const std::pair<int, T> &a, const std::pair<int, T> &b) { return a.first < b.first; });
         for(int j = first ; j < last ; j ++)
         {
            cols[j] = row[j-first].first;
            vals[j] = row[j-first].second;
            if(j > first && cols[j] == cols[j-1])
            {
               return "duplicate entries in a row";
            }
         }
      }
      return NULL;
   }
}

/* The scalar type is hidden behind this base class */
struct PargemslrSolverStruct
{
   PargemslrSolverStruct() : _comm(MPI_COMM_NULL), _self(MPI_COMM_SELF), _ready(false), _empty(false)
   {
      PargemslrSetDefaultParameterArray(_params);
      _params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = 0;
      memset(&_info, 0, sizeof(_info));
   }

   virtual ~PargemslrSolverStruct() {}

   virtual int Setup(const PargemslrMatrix &matrix) = 0;
   virtual int Apply(const void *b, void *x, PargemslrLocation location) = 0;
   virtual void Reset() = 0;

   int Error(int code, const char *format, ...)
   {
      char buffer[1024];
      va_list args;
      va_start(args, format);
      vsnprintf(buffer, sizeof(buffer), format, args);
      va_end(args);
      _message = buffer;
      return code;
   }

   double        _params[PARGEMSLR_IO_SIZE];
   MPI_Comm      _comm;
   MPI_Comm      _self;
   bool          _ready;
   bool          _empty;     /* the global size is 0 */
   PargemslrInfo _info;
   std::string   _message;
};

namespace
{
   template <typename T>
   class SolverImpl : public PargemslrSolverStruct
   {
   public:
      typedef ParallelCsrMatrixClass<T>                        MatrixType;
      typedef ParallelVectorClass<T>                           VectorType;
      typedef ParallelGemslrClass<MatrixType, VectorType, T>   PrecondType;

      SolverImpl() : _precond(NULL), _location(kMemoryHost), _location_c(PARGEMSLR_C_HOST), _nrow(0) {}
      ~SolverImpl() { this->Reset(); }

      int Setup(const PargemslrMatrix &matrix)
      {
         this->Reset();
         if(matrix.comm == MPI_COMM_NULL)
         {
            return this->Error(PARGEMSLR_C_ERR_ARGUMENT, "the matrix has no communicator");
         }
         MPI_Comm_dup(matrix.comm, &this->_comm);

         int err;
         {
            GlobalState state(this->_comm, this->_self);
            err = this->SetupPrecond(matrix);
         }
         if(err != PARGEMSLR_C_SUCCESS)
         {
            this->Reset();
            return err;
         }
         this->_ready = true;
         return PARGEMSLR_C_SUCCESS;
      }

      int Apply(const void *b, void *x, PargemslrLocation location)
      {
         /* these checks are not collective, the arguments must be wrong on all ranks or on none */
         if(!this->_ready)
         {
            return this->Error(PARGEMSLR_C_ERR_ORDER, "apply before a successful setup");
         }
         if(location != this->_location_c)
         {
            return this->Error(PARGEMSLR_C_ERR_ARGUMENT, "the vectors and the matrix are not at the same location");
         }
         if(this->_nrow > 0 && (!b || !x))
         {
            return this->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing vector");
         }
         if(this->_empty)
         {
            return PARGEMSLR_C_SUCCESS;
         }
         GlobalState state(this->_comm, this->_self);
         return this->ApplyPrecond((T*)b, (T*)x);
      }

      void Reset()
      {
         this->_ready = false;
         this->_empty = false;
         memset(&this->_info, 0, sizeof(this->_info));
         if(this->_comm != MPI_COMM_NULL)
         {
            {
               GlobalState state(this->_comm, this->_self);
               this->_vec_x.Clear();
               this->_vec_b.Clear();
               this->_copy.clear();
               if(this->_precond)
               {
                  this->_precond->Clear();
                  delete this->_precond;
                  this->_precond = NULL;
               }
            }
            MPI_Comm_free(&this->_comm);
         }
      }

   private:

      /* Agree on an error: the ranks return the code of the lowest rank that failed */
      int AgreeOnError(int code)
      {
         int size, rank;
         struct { int code; int rank; } local, global;
         MPI_Comm_size(this->_comm, &size);
         MPI_Comm_rank(this->_comm, &rank);
         local.code = (code == PARGEMSLR_C_SUCCESS) ? 1 : 0;
         local.rank = rank;
         MPI_Allreduce(&local, &global, 1, MPI_2INT, MPI_MINLOC, this->_comm);
         if(global.code == 1)
         {
            return PARGEMSLR_C_SUCCESS;
         }
         int failed_code = code;
         MPI_Bcast(&failed_code, 1, MPI_INT, global.rank, this->_comm);
         if(code == PARGEMSLR_C_SUCCESS)
         {
            this->Error(failed_code, "error on MPI rank %d", global.rank);
         }
         return failed_code;
      }

      /* all ranks must have the same options, the print level is the one of rank 0 */
      bool SameOptions()
      {
         std::vector<double> root(this->_params, this->_params + PARGEMSLR_IO_SIZE);
         MPI_Bcast(root.data(), PARGEMSLR_IO_SIZE, MPI_DOUBLE, 0, this->_comm);
         this->_params[PARGEMSLR_IO_GENERAL_PRINT_LEVEL] = root[PARGEMSLR_IO_GENERAL_PRINT_LEVEL];
         int same = std::equal(root.begin(), root.end(), this->_params) ? 1 : 0;
         MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_MIN, this->_comm);
         return same == 1;
      }

      int CheckPartition(const PargemslrMatrix &matrix)
      {
         if(matrix.nrow_local < 0 || matrix.ncol_offd < 0)
         {
            return this->Error(PARGEMSLR_C_ERR_MATRIX, "negative local size");
         }
         if(this->_location < 0)
         {
            return this->Error(PARGEMSLR_C_ERR_ARGUMENT, "this build does not support the memory location");
         }
         if(matrix.ncol_offd > 0 && !matrix.offd_map)
         {
            return this->Error(PARGEMSLR_C_ERR_MATRIX, "missing map of the off-diagonal columns");
         }
         long int row_end = matrix.row_start + matrix.nrow_local;
         for(int i = 0 ; i < matrix.ncol_offd ; i ++)
         {
            long int col = matrix.offd_map[i];
            if(col < 0 || col >= matrix.nrow_global || (col >= matrix.row_start && col < row_end))
            {
               return this->Error(PARGEMSLR_C_ERR_MATRIX, "off-diagonal column %ld is out of range", col);
            }
         }
         std::vector<long int> cols(matrix.offd_map, matrix.offd_map + matrix.ncol_offd);
         std::sort(cols.begin(), cols.end());
         if(std::adjacent_find(cols.begin(), cols.end()) != cols.end())
         {
            return this->Error(PARGEMSLR_C_ERR_MATRIX, "duplicate columns in the off-diagonal map");
         }
         return PARGEMSLR_C_SUCCESS;
      }

      int CheckRowStarts(const PargemslrMatrix &matrix)
      {
         long int nrow = matrix.nrow_local, end = 0, total = 0;
         MPI_Scan(&nrow, &end, 1, MPI_LONG, MPI_SUM, this->_comm);
         MPI_Allreduce(&nrow, &total, 1, MPI_LONG, MPI_SUM, this->_comm);
         if(end - nrow != matrix.row_start || total != matrix.nrow_global)
         {
            return this->Error(PARGEMSLR_C_ERR_MATRIX, "the row partition is not contiguous over the ranks");
         }
         return PARGEMSLR_C_SUCCESS;
      }

      int SetupPrecond(const PargemslrMatrix &matrix)
      {
         this->_location_c = matrix.location;
         this->_location = LibraryLocation(matrix.location);
         this->_nrow = matrix.nrow_local;

         /* the ranks would wait for each other with different options */
         if(!this->SameOptions())
         {
            return this->Error(PARGEMSLR_C_ERR_OPTION, "the options are not the same on all ranks");
         }

         /* the row starts are collective, check them after the local checks agree */
         int err = this->AgreeOnError(this->CheckPartition(matrix));
         if(err != PARGEMSLR_C_SUCCESS)
         {
            return err;
         }
         err = this->AgreeOnError(this->CheckRowStarts(matrix));
         if(err != PARGEMSLR_C_SUCCESS)
         {
            return err;
         }
         if(matrix.nrow_global == 0)
         {
            this->_empty = true;
            return PARGEMSLR_C_SUCCESS;
         }

#ifdef PARGEMSLR_CUDA
         if(parallel_log::_cublas_handle == NULL)
         {
            PargemslrInitCUDA();
         }
#endif

         MatrixType *mat = new MatrixType();
         err = PARGEMSLR_C_SUCCESS;
         {
            parallel_log parlog(this->_comm);
            mat->Setup(matrix.nrow_local, matrix.row_start, matrix.nrow_global,
                       matrix.nrow_local, matrix.row_start, matrix.nrow_global, parlog);
         }
         const char *message = NULL;
         try
         {
            /* the off-diagonal columns in increasing global order */
            const long int *map = matrix.offd_map;
            std::vector<int> order(matrix.ncol_offd), new_cols(matrix.ncol_offd);
            for(int i = 0 ; i < matrix.ncol_offd ; i ++)
            {
               order[i] = i;
            }
            std::sort(order.begin(), order.end(), [map](int a, int b) { return map[a] < map[b]; });
            mat->GetOffdMap().Setup(matrix.ncol_offd);
            for(int i = 0 ; i < matrix.ncol_offd ; i ++)
            {
               mat->GetOffdMap()[i] = map[order[i]];
               new_cols[order[i]] = i;
            }

            message = CopyBlock(mat->GetDiagMat(), matrix.nrow_local, matrix.nrow_local,
                                matrix.diag_i, matrix.diag_j, (const T*)matrix.diag_a, std::vector<int>(), this->_location);
            if(!message)
            {
               message = CopyBlock(mat->GetOffdMat(), matrix.nrow_local, matrix.ncol_offd,
                                   matrix.offd_i, matrix.offd_j, (const T*)matrix.offd_a, new_cols, this->_location);
            }
            if(message)
            {
               err = this->Error(PARGEMSLR_C_ERR_MATRIX, "%s", message);
            }
         }
         catch(const std::bad_alloc&)
         {
            err = this->Error(PARGEMSLR_C_ERR_MEMORY, "out of memory");
         }

         long int nnz[3] = {0, 0, 0};
         if(err == PARGEMSLR_C_SUCCESS)
         {
            const int *diag_i = mat->GetDiagMat().GetI(), *offd_i = mat->GetOffdMat().GetI();
            for(int i = 0 ; i < matrix.nrow_local ; i ++)
            {
               if(diag_i[i+1] == diag_i[i] && offd_i[i+1] == offd_i[i])
               {
                  err = this->Error(PARGEMSLR_C_ERR_MATRIX, "row %ld is empty", matrix.row_start + i);
                  break;
               }
            }
            nnz[0] = (long int)diag_i[matrix.nrow_local] + offd_i[matrix.nrow_local];
         }
         err = this->AgreeOnError(err);
         if(err != PARGEMSLR_C_SUCCESS)
         {
            mat->Clear();
            delete mat;
            return err;
         }

         mat->SetupMatvec();
         mat->MoveData(this->_location);

         this->_precond = new PrecondType();
         this->_precond->SetWithParameterArray(this->_params);
         this->_precond->SetMatrixP(mat);
         this->_precond->SetOwnMatrix(true);
         this->_precond->SetSolveLocation(this->_location);

         /* work vectors of the setup, the vectors of the caller are not used */
         VectorType x, b;
         {
            parallel_log parlog(this->_comm);
            x.Setup(this->_nrow, this->_location, true, parlog);
            b.Setup(this->_nrow, this->_location, true, parlog);
         }

         /* fixed seed: the same matrix always gives the same preconditioner */
         auto engine = pargemslr_global::_mersenne_twister_engine;
         pargemslr_global::_mersenne_twister_engine.seed(0);
         try
         {
            err = this->_precond->Setup(x, b);
         }
         catch(const std::bad_alloc&)
         {
            err = PARGEMSLR_C_ERR_MEMORY;
         }
         pargemslr_global::_mersenne_twister_engine = engine;

         if(err != PARGEMSLR_SUCCESS)
         {
            err = this->Error(PARGEMSLR_C_ERR_SETUP, "the setup phase failed with error %d", err);
         }
         err = this->AgreeOnError(err);
         if(err != PARGEMSLR_C_SUCCESS)
         {
            return err;
         }

         this->_vec_x.SetupPtrStr(*mat);
         this->_vec_b.SetupPtrStr(*mat);

         /* the ILU does not pivot, one solve shows if a factor overflowed */
         T one = 1.0;
         b.Fill(one);
         err = this->ApplyPrecond(b.GetData(), x.GetData());
         if(err == PARGEMSLR_C_SUCCESS)
         {
            x.MoveData(kMemoryHost);
            const T *data = x.GetData();
            for(int i = 0 ; i < this->_nrow ; i ++)
            {
               if(!IsFinite(data[i]))
               {
                  err = this->Error(PARGEMSLR_C_ERR_NUMERICAL,
                                    "the preconditioner has Inf or NaN, a pivot of the ILU is zero or too small");
                  break;
               }
            }
         }
         err = this->AgreeOnError(err);
         if(err != PARGEMSLR_C_SUCCESS)
         {
            return err;
         }

         this->_precond->GetNumNonzeros(nnz[1], nnz[2]);
         MPI_Allreduce(&nnz[0], &this->_info.nnz_matrix, 1, MPI_LONG, MPI_SUM, this->_comm);
         this->_info.nnz_ilu = nnz[1];
         this->_info.nnz_lowrank = nnz[2];
         return PARGEMSLR_C_SUCCESS;
      }

      int ApplyPrecond(T *b, T *x)
      {
         if(b == x && this->_nrow > 0)
         {
            /* the solve can't run in place */
            if(this->_location != kMemoryHost)
            {
               return this->Error(PARGEMSLR_C_ERR_ARGUMENT, "b and x are the same vector");
            }
            this->_copy.resize(this->_nrow);
            PARGEMSLR_MEMCPY( this->_copy.data(), b, this->_nrow, kMemoryHost, this->_location, T);
            b = this->_copy.data();
         }
         this->_vec_x.UpdatePtr(x, this->_location);
         this->_vec_b.UpdatePtr(b, this->_location);
         int err = this->_precond->Solve(this->_vec_x, this->_vec_b);
         if(err != PARGEMSLR_SUCCESS)
         {
            return this->Error(PARGEMSLR_C_ERR_SETUP, "the solve failed with error %d", err);
         }
         return PARGEMSLR_C_SUCCESS;
      }

      PrecondType      *_precond;
      int               _location;
      PargemslrLocation _location_c;
      int               _nrow;
      VectorType        _vec_x;
      VectorType        _vec_b;
      std::vector<T>    _copy;
   };
}

extern "C"
{

int PargemslrLibraryInit(MPI_Comm comm, int nthreads)
{
   if(comm == MPI_COMM_NULL || nthreads < 1)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(parallel_log::_gcomm == NULL)
   {
      PargemslrInitMpi(comm);
   }
   PargemslrInitOpenMP(nthreads);
#ifdef PARGEMSLR_CUDA
   if(parallel_log::_cublas_handle == NULL)
   {
      PargemslrInitCUDA();
   }
#endif
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrLibraryFinalize(void)
{
   PargemslrFinalizeMpi();
   PargemslrFinalizeOpenMP();
#ifdef PARGEMSLR_CUDA
   if(parallel_log::_cublas_handle != NULL)
   {
      PargemslrFinalizeCUDA();
   }
#endif
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverCreate(PargemslrScalarType type, PargemslrSolver *solver)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   *solver = NULL;
   try
   {
      /* a C program can pass any value, which C++ must not read as an enum */
      unsigned int type_id = 0;
      std::memcpy(&type_id, &type, sizeof(type));
      switch(type_id)
      {
         case PARGEMSLR_C_FLOAT:          *solver = new SolverImpl<float>(); break;
         case PARGEMSLR_C_DOUBLE:         *solver = new SolverImpl<double>(); break;
         case PARGEMSLR_C_COMPLEX_FLOAT:  *solver = new SolverImpl<complexs>(); break;
         case PARGEMSLR_C_COMPLEX_DOUBLE: *solver = new SolverImpl<complexd>(); break;
         default: return PARGEMSLR_C_ERR_ARGUMENT;
      }
   }
   catch(const std::bad_alloc&)
   {
      return PARGEMSLR_C_ERR_MEMORY;
   }
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverDestroy(PargemslrSolver *solver)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   delete *solver;
   *solver = NULL;
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverSetOption(PargemslrSolver solver, const char *name, const char *value)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(!name || !value)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing option name or value");
   }
   const OptionEntry *option = FindOption(name);
   if(!option)
   {
      return solver->Error(PARGEMSLR_C_ERR_OPTION, "unknown option %s", name);
   }
   if(!ParseOption(*option, value, solver->_params))
   {
      return solver->Error(PARGEMSLR_C_ERR_OPTION, "invalid value %s for option %s (%s)", value, option->name, option->range);
   }
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverGetOption(PargemslrSolver solver, const char *name, char *value, size_t length)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(!name || !value || length == 0)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing option name or value");
   }
   const OptionEntry *option = FindOption(name);
   if(!option)
   {
      return solver->Error(PARGEMSLR_C_ERR_OPTION, "unknown option %s", name);
   }
   double number = solver->_params[option->slots[0]];
   int written = -1;
   if(option->kind == kOptionEnum)
   {
      for(const OptionValue *entry = option->values ; entry->name ; entry ++)
      {
         if(entry->value == (int)number)
         {
            written = snprintf(value, length, "%s", entry->name);
            break;
         }
      }
   }
   else
   {
      /* a short form that gives the same number */
      double check = 0.0;
      char   buffer[64];
      for(int digits = option->kind == kOptionInt ? 10 : 6 ; digits <= 17 ; digits ++)
      {
         snprintf(buffer, sizeof(buffer), "%.*g", digits, number);
         if(ParseNumber(buffer, check) && check == number)
         {
            break;
         }
      }
      written = snprintf(value, length, "%s", buffer);
   }
   if(written < 0 || (size_t)written >= length)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "the buffer is too short for option %s", option->name);
   }
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverSetOptionsFromFile(PargemslrSolver solver, const char *filename)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(!filename)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing file name");
   }
   FILE *file = fopen(filename, "r");
   if(!file)
   {
      return solver->Error(PARGEMSLR_C_ERR_FILE, "cannot open %s", filename);
   }
   std::vector<std::string> lines;
   char buffer[1024];
   while(fgets(buffer, sizeof(buffer), file))
   {
      lines.push_back(buffer);
   }
   fclose(file);

   /* line 8 of the TESTS/parallel format is the Krylov subspace dimension */
   const InputsLine *format = kInputsHypre;
   size_t            nlines = sizeof(kInputsHypre) / sizeof(InputsLine);
   if(lines.size() >= 8 && lines[7].find("kdim") != std::string::npos)
   {
      format = kInputsParallel;
      nlines = sizeof(kInputsParallel) / sizeof(InputsLine);
   }

   double params[PARGEMSLR_IO_SIZE];
   std::copy(solver->_params, solver->_params + PARGEMSLR_IO_SIZE, params);
   for(size_t i = 0 ; i < nlines && i < lines.size() ; i ++)
   {
      /* "values  n. name = comment" */
      char label[32], *save = NULL;
      snprintf(label, sizeof(label), "%d.", (int)i+1);
      std::vector<char> line(lines[i].begin(), lines[i].end());
      line.push_back('\0');
      char *word = strtok_r(line.data(), " \t\r\n", &save);
      for(int j = 0 ; j < 4 && word && strcmp(word, label) ; j ++)
      {
         const char *name = format[i][j];
         if(name)
         {
            const OptionEntry *option = FindOption(name);
            double number;
            if(j > 0 && !ParseNumber(word, number))
            {
               /* a comment, the remaining values are optional */
               break;
            }
            if(!ParseOption(*option, word, params))
            {
               if(i+1 == nlines && lines[i].find(label) == std::string::npos)
               {
                  /* the last line is optional, this is a note at the end of an older file */
                  break;
               }
               return solver->Error(PARGEMSLR_C_ERR_FILE, "%s line %d: invalid value %s for option %s (%s)",
                                    filename, (int)i+1, word, option->name, option->range);
            }
         }
         word = strtok_r(NULL, " \t\r\n", &save);
      }
   }
   std::copy(params, params + PARGEMSLR_IO_SIZE, solver->_params);
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverSetup(PargemslrSolver solver, const PargemslrMatrix *matrix)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(!matrix)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing matrix");
   }
   try
   {
      return solver->Setup(*matrix);
   }
   catch(const std::bad_alloc&)
   {
      return solver->Error(PARGEMSLR_C_ERR_MEMORY, "out of memory");
   }
}

int PargemslrSolverReset(PargemslrSolver solver)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   solver->Reset();
   return PARGEMSLR_C_SUCCESS;
}

int PargemslrSolverApply(PargemslrSolver solver, const void *b, void *x, PargemslrLocation location)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   try
   {
      return solver->Apply(b, x, location);
   }
   catch(const std::bad_alloc&)
   {
      return solver->Error(PARGEMSLR_C_ERR_MEMORY, "out of memory");
   }
}

int PargemslrSolverGetInfo(PargemslrSolver solver, PargemslrInfo *info)
{
   if(!solver)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(!info)
   {
      return solver->Error(PARGEMSLR_C_ERR_ARGUMENT, "missing info");
   }
   if(!solver->_ready)
   {
      return solver->Error(PARGEMSLR_C_ERR_ORDER, "no information before a successful setup");
   }
   *info = solver->_info;
   return PARGEMSLR_C_SUCCESS;
}

const char* PargemslrSolverGetErrorMessage(PargemslrSolver solver)
{
   return solver ? solver->_message.c_str() : "missing solver";
}

int PargemslrOptionGetCount(void)
{
   return kNumOptions;
}

int PargemslrOptionGetDescription(int index, const char **name, const char **values, const char **help)
{
   if(index < 0 || index >= kNumOptions)
   {
      return PARGEMSLR_C_ERR_ARGUMENT;
   }
   if(name)   { *name = kOptions[index].name; }
   if(values) { *values = kOptions[index].range; }
   if(help)   { *help = kOptions[index].help; }
   return PARGEMSLR_C_SUCCESS;
}

}
