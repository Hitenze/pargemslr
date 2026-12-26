# Partitioning and orderings

ParGeMSLR has its own graph algorithms: a parallel k-way partitioner for the levels, vertex
separators, nested dissection, and minimum degree. They work on the graph of $A + A^T$ without the
diagonal.

## k-way partitioning

The partitioner is a multilevel method.

1. **Coarsening.** A heavy-edge matching pairs neighboring vertices, and each pair becomes one
   vertex of a smaller graph. Vertex and edge weights are added up, so an edge cut in the coarse
   graph has the same size in the original one.
2. **Initial partition.** The coarsest graph is split by recursive bisection. Every rank does this
   with another random seed, and the best partition is used.
3. **Refinement.** The partition is projected back level by level. On each level vertices move to a
   neighboring part if this reduces the cut and keeps the parts balanced.

Each rank has a part of the vertices, and coarsening and refinement run in parallel. Only the
coarsest graph is copied to all ranks. If the copy is larger than 256 MB, a warning suggests a
build with ParMETIS.

The result depends on the graph, the number of parts and the distribution of the rows. It is the same
in every run.

## Vertex separators

A partition gives an edge cut. The vertices at both ends of the cut edges separate the parts, but one
end of each cut edge is enough. ParGeMSLR reduces them to a smaller set that still separates the
parts, and this set is the interface of the GeMSLR level. A smaller interface gives smaller levels
and a smaller low-rank correction.

For nested dissection a bipartite matching gives the smallest separator in the cut edges, and a
refinement with vertex moves improves it.

## Nested dissection

`IluClass` uses nested dissection as an ordering of a local matrix. It is the default of the
supernodal ILU for large three-dimensional problems.

1. Vertices with the same neighbors are merged.
2. The graph is split with a vertex separator, and the two halves are split again, until a part has
   at most 500 vertices. The separators come last in the ordering.
3. A minimum degree pass orders the vertices inside the parts and separators and follows the
   dissection tree.

## Minimum degree and RCM

AMD eliminates the vertex with the smallest approximate degree. It is fast and good for
two-dimensional problems and for matrices of moderate size. Dense rows are put at the end. RCM
numbers the graph by breadth-first levels and gives a small bandwidth.

## Use it from C++

The partitioner and the orderings are functions of `CsrMatrixClass` and `ParallelCsrMatrixClass`,
see [Matrices and vectors](/reference/matrices/#orderings-and-partitioning).

With `-DPARGEMSLR_ENABLE_PARMETIS=ON` METIS and ParMETIS replace the partitioner and nested
dissection, see [Building](/guide/building/#parmetis).

<References :entries="['karypis-kumar-1998a', 'karypis-kumar-1998b', 'karypis-kumar-1999', 'karypis-kumar-1997', 'hendrickson-leland-1995', 'fiduccia-mattheyses-1982', 'sanchis-1989', 'hopcroft-karp-1973', 'pothen-fan-1990', 'ashcraft-liu-1998a', 'george-1973', 'hendrickson-rothberg-1998', 'ashcraft-liu-1998b', 'amestoy-davis-duff-1996', 'amestoy-davis-duff-2004', 'george-liu-1989', 'ashcraft-1995', 'cuthill-mckee-1969']" />
