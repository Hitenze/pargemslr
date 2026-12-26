# C++ reference

A C++ program includes `pargemslr.hpp`. All names are in the namespace `pargemslr`.

- [Matrices and vectors](/reference/matrices/): distributed and local matrices, reading and building
  them, products, orderings.
- [Solvers and preconditioners](/reference/solvers/): FGMRES, ILU, block Jacobi and the common base
  class.
- [Parallel GeMSLR](/reference/gemslr/): `ParallelGemslrClass` and its setters.
- [Parameter array](/reference/parameter-array/): the entries that set the options.

[Usage](/guide/usage/#calling-the-library-from-c) has a complete program with its `CMakeLists.txt`,
and [Examples](/guide/examples/) has more. For a library with a C interface, see [C
interface](/interfaces/c/).

## Template parameters

The solver classes are templates `<class MatrixType, class VectorType, typename DataType>`.
`DataType` is `float`, `double`, `complexs` (single complex) or `complexd` (double complex).

| | Matrix | Vector |
|---|---|---|
| Distributed over the ranks | `ParallelCsrMatrixClass<T>` | `ParallelVectorClass<T>` |
| On one rank | `CsrMatrixClass<T>` | `SequentialVectorClass<T>` |

The library has short names for the common combinations:

| Type | Name for `double` |
|---|---|
| `ParallelCsrMatrixClass<double>` | `matrix_csr_par_double` |
| `ParallelVectorClass<double>` | `vector_par_double` |
| `CsrMatrixClass<double>` | `matrix_csr_double` |
| `SequentialVectorClass<double>` | `vector_seq_double` |
| `FlexGmresClass` with parallel types | `fgmres_csr_par_double` |
| `ParallelGemslrClass` with parallel types | `precond_gemslr_csr_par_double` |
| `IluClass` with local types | `precond_ilu_csr_seq_double` |

For the other scalar types the name ends with `float`, `complexs` or `complexd`. `vector_int` and
`vector_long` are vectors of `int` and `long int`.

Global row and column numbers are `long int`. The local sizes and the number of local nonzeros must
fit in an `int`.

## Start and end

<!-- api: SRC/utils/parallel.hpp -->
```cpp
int PargemslrInit(int *argc, char ***argv);
int PargemslrFinalize();
int PargemslrInitMpi(MPI_Comm comm);
int PargemslrFinalizeMpi();
int PargemslrInitOpenMP(int nthreads);
int PargemslrInitCUDA();
int PargemslrFinalizeCUDA();
```

`PargemslrInit` calls `MPI_Init` and reads the option `-nthreads` of the command line. In a program
that calls `MPI_Init` itself, use `PargemslrInitMpi` with the communicator of the library and
`PargemslrFinalizeMpi` before `MPI_Finalize`. In CUDA builds also call `PargemslrInitCUDA` and
`PargemslrFinalizeCUDA`. Matrices, vectors and solvers must be destroyed before the library is
finalized, so put them in a block of their own.

`parallel_log` holds a communicator. A default-constructed one is the communicator of the library,
and `parallel_log(comm)` uses `comm`. The static members `parallel_log::_grank` and
`parallel_log::_gsize` are the rank and the number of ranks.

## Error codes

Most functions return `PARGEMSLR_SUCCESS`, which is 0, or an error code.

| Code | Meaning |
|---|---|
| `PARGEMSLR_ERROR_INVALED_OPTION` | invalid value of an option |
| `PARGEMSLR_ERROR_INVALED_PARAM` | invalid argument |
| `PARGEMSLR_ERROR_IO_ERROR` | a file cannot be read or has a wrong format |
| `PARGEMSLR_ERROR_DOUBLE_INIT_FREE` | second call of an init or finalize function |
| `PARGEMSLR_ERROR_FUNCTION_CALL_ERR` | wrong order of the calls, for example a solve before the setup |
| `PARGEMSLR_ERROR_MEMORY_LOCATION` | the data is at a memory location that the function does not support |

## Memory location

Matrices, vectors and preconditioners are in host memory (`kMemoryHost`). In CUDA builds
`MoveData(kMemoryDevice)` moves a matrix or a vector to the GPU, and
`SetSolveLocation(kMemoryDevice)` of the solver selects where the solve runs. The setup runs on the
host.
