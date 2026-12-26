# Matrices and vectors

## ParallelCsrMatrixClass

`ParallelCsrMatrixClass<T>` is a sparse matrix whose rows are split into blocks of consecutive rows,
one per rank. Each rank stores its rows in two CSR matrices: the diagonal block with the columns
that belong to the rank, and the off-diagonal block with all others.

### Create a matrix

<!-- api: SRC/matrices/parallel_csr_matrix.hpp -->
```cpp
int ReadFromSingleMMFile(const char *matfile, int idxin, parallel_log &parlog);
int ReadFromSingleMMFileParallel(const char *matfile, int idxin, parallel_log &parlog);
int ReadFromDistributedCSR( const long int *row_starts, int idxin, const long int *dist_i, const long int *dist_j, const T *dist_data, parallel_log &parlog);
int ReadFromDistributedCSR( const long int *row_starts, const long int *col_starts, int idxin, const long int *dist_i, const long int *dist_j, const T *dist_data, parallel_log &parlog);
int Laplacian(int nx, int ny, int nz, int dx, int dy, int dz, T alphax, T alphay, T alphaz, T shift, parallel_log &parlog, bool rand_perturb = false);
int Helmholtz(int n, int dx, int dy, int dz, T w, parallel_log &parlog);
```

- `idxin` is the first index of the input, 1 for Matrix Market files and usually 0 for CSR arrays.
- [Large and distributed matrices](/guide/usage/#large-and-distributed-matrices) compares the two
  file readers and explains the CSR input.
- `Laplacian` is the convection-diffusion problem of the grid drivers on `nx` × `ny` × `nz` points.
  The ranks form a `dx` × `dy` × `dz` grid, so `dx*dy*dz` must be the number of ranks. The diagonal
  is 6 − `shift` in three dimensions, and the entries of the neighbors in the x direction are −1 ±
  `alphax`, the same for y and z. For a two-dimensional problem set `nz` to 1. The diagonal is then
  4 − `shift`.

### Use it

<!-- api: SRC/matrices/parallel_csr_matrix.hpp -->
```cpp
int SetupMatvec();
virtual int MatVec( char trans, const T &alpha, const VectorClass<T> &x, const T &beta, VectorClass<T> &y);
int Transpose(ParallelCsrMatrixClass<T> &AT);
virtual int Scale(const T &alpha);
CsrMatrixClass<T>& GetDiagMat();
CsrMatrixClass<T>& GetOffdMat();
vector_long& GetOffdMap();
virtual int GetNumRowsLocal() const;
long int GetNumRowsGlobal() const;
long int GetRowStartGlobal() const;
virtual long int GetNumNonzeros() const;
virtual int MoveData( const int &location);
virtual int Clear();
```

- Call `SetupMatvec` once after the matrix is complete. It sets up the communication of `MatVec`.
- `MatVec` computes $y = \alpha A x + \beta y$ with `trans` equal to `'N'`. For products with $A^T$
  use `Transpose` first.
- Column `j` of the off-diagonal block is the global column `GetOffdMap()[j]`.
- `GetNumNonzeros` returns the global number. All ranks must call it.

## ParallelVectorClass

<!-- api: SRC/vectors/parallel_vector.hpp -->
```cpp
int Setup(int n_local, bool setzero, parallel_log &parlog);
int ReadFromSingleMMFile(const char *vecfile, int idxin);
int WriteToDisk( const char *datafilename);
virtual T* GetData() const;
virtual T& operator[] (int i);
virtual int GetLengthLocal() const;
virtual long int GetLengthGlobal() const;
virtual int Fill(const T &v);
virtual int Rand();
virtual int Scale( const T &alpha);
virtual int Axpy( const T &alpha, const VectorClass<T> &x);
virtual int Dot( const VectorClass<T> &y, T &t) const;
virtual int Norm2( double &norm) const;
virtual int MoveData( const int &location);
virtual int Clear();
```

- `Setup` allocates `n_local` entries on each rank. Use `A.GetNumRowsLocal()` for a vector that fits
  to a matrix.
- `GetData` returns the local entries, and `operator[]` one of them.
- `ReadFromSingleMMFile` reads an n × 1 matrix in the `coordinate` format. The vector must be set up
  first.
- `Axpy` computes $y = \alpha x + y$ for the vector $y$ of the call. `Norm2` also has a version with
  a `float`.

`SequentialVectorClass<T>` has the same functions without the communicator:
`Setup(int n, bool setzero)`.

## CsrMatrixClass

`CsrMatrixClass<T>` is a CSR matrix on one rank.

<!-- api: SRC/matrices/csr_matrix.hpp -->
```cpp
int Setup(int nrows, int ncols, int nnz);
int* GetI() const;
int* GetJ() const;
T* GetData() const;
int SetNumNonzeros();
int ReadFromMMFile(const char *matfile, int idxin);
int Laplacian(int nx, int ny, int nz, T alphax, T alphay, T alphaz, T shift, bool rand_perturb = false);
int SortRow();
int SumDuplicates();
int Transpose(CsrMatrixClass<T> &AT);
virtual int MatVec( char trans, const T &alpha, const VectorClass<T> &x, const T &beta, VectorClass<T> &y);
virtual int GetNumRowsLocal() const;
virtual long int GetNumNonzeros() const;
```

To build a matrix from your own arrays, call `Setup`, copy the row pointer, the column indices and
the values to `GetI()`, `GetJ()` and `GetData()`, and call `SetNumNonzeros`. The indices start from
0. `MatVec` computes $y = \alpha\, \mathrm{op}(A) x + \beta y$ with $\mathrm{op}(A) = A$, $A^T$ or
$A^H$ for `trans` equal to `'N'`, `'T'` or `'C'`.

`DenseMatrixClass<T>` stores dense matrices by columns, and `CooMatrixClass<T>` matrices in
coordinate format.

## Orderings and partitioning

These functions work on a `CsrMatrixClass<T>` and use the pattern of $A + A^T$:

<!-- api: SRC/matrices/matrixops.hpp -->
```cpp
int CsrMatrixRcmHost(CsrMatrixClass<T> &A, vector_int &perm);
int CsrMatrixAmdHost(CsrMatrixClass<T> &A, vector_int &perm);
int CsrMatrixNdHost(CsrMatrixClass<T> &A, vector_int &perm);
```

`perm[k]` is the old index of row `k` of the reordered matrix.

The graph partitioner and the nested dissection are plain functions on adjacency arrays with 64-bit
integers, in the namespace `pargemslr::gpart`:

<!-- api: SRC/utils/graph_partition.hpp -->
```cpp
gidx_t PartKway(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                gidx_t nparts, double ubfactor, unsigned long seed, gidx_t *part);
gidx_t NodeBisect(gidx_t n, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, double ubfactor,
                  unsigned long seed, gidx_t *part);
gidx_t ParPartKway(const gidx_t *vtxdist, const gidx_t *xadj, const gidx_t *adjncy, const gidx_t *vwgt, const gidx_t *adjwgt,
                   gidx_t nparts, double ubfactor, gidx_t *part, MPI_Comm comm);
```

They are not part of `pargemslr.hpp`. Include
[`graph_partition.hpp`](ParGeMSLR/SRC/utils/graph_partition.hpp), which also describes the
arguments. `ubfactor` is the largest part weight divided by the average, for example 1.03. `vwgt`
and `adjwgt` can be `NULL`. `PartKway` and `ParPartKway` return the edge cut, `NodeBisect` the
weight of the separator.
