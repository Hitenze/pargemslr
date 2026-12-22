#ifndef PARGEMSLR_HYPRE_H
#define PARGEMSLR_HYPRE_H

/**
 * @file HYPRE_pargemslr.hpp
 * @brief The interface for hypre, with the internal hypre headers. New code can use HYPRE_pargemslr.h.
 */
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "_hypre_utilities.h"
#include "_hypre_utilities.hpp"
#include "HYPRE.h"
#include "HYPRE_parcsr_mv.h"

#include "HYPRE_IJ_mv.h"
#include "_hypre_IJ_mv.h"
#include "HYPRE_parcsr_ls.h"
#include "_hypre_parcsr_mv.h"
#include "HYPRE_krylov.h"

#include "HYPRE_pargemslr.h"

#endif
