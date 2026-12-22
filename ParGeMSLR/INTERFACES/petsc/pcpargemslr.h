#ifndef PCPARGEMSLR_H
#define PCPARGEMSLR_H

/**
 * @file pcpargemslr.h
 * @brief GeMSLR as a PETSc preconditioner.
 * @details After PCParGeMSLRRegister, use PCSetType(pc, PCPARGEMSLR) or -pc_type pargemslr.
 *          An unmodified PETSc program can load it with -dll_append <path>/libpargemslr_petsc.so.
 *
 *          All options of pargemslr_c.h are PETSc options with the prefix -pc_pargemslr_, for example
 *          -pc_pargemslr_global_precond GEMSLR -pc_pargemslr_ilu_droptol 1e-3. See also -help.
 *          With the inner iteration (the default of the GEMSLR and ESCHUR options) the preconditioner
 *          changes from one iteration to the next, use a flexible solver such as -ksp_type fgmres.
 */

#include <petscpc.h>

#define PCPARGEMSLR "pargemslr"

/* Register the type, after PetscInitialize. */
PETSC_EXTERN PetscErrorCode PCParGeMSLRRegister(void);

/* Set an option, for example ("ilu_droptol", "1e-3"). Used by the next PCSetUp. */
PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOption(PC pc, const char name[], const char value[]);

/* Set the options in a file, in the format of TESTS/parallel/inputs. */
PETSC_EXTERN PetscErrorCode PCParGeMSLRSetOptionsFromFile(PC pc, const char filename[]);

#endif
