#ifndef PARGEMSLR_NATIVE_SOLVE_H
#define PARGEMSLR_NATIVE_SOLVE_H

#include "pargemslr_c.h"

/* Solve A*x = b with FGMRES and the C++ classes as in TESTS/parallel, from x = 0.
 * inputs is a file in the TESTS/parallel format. Also returns precond_b = M^{-1} b.
 * Returns the number of iterations, or -1. */
int NativeSolve(PargemslrScalarType type, const PargemslrMatrix &A, const char *inputs, double tol, int kdim, int maxits,
                const void *b, void *x, void *precond_b);

#endif
