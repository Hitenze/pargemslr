<script setup>
import { data } from "../options.data";
</script>

# Parallel GeMSLR

`ParallelGemslrClass<ParallelCsrMatrixClass<T>, ParallelVectorClass<T>, T>` is the class behind all
interfaces and parallel drivers. The option `global_precond` selects GeMSLR, ESCHUR or block Jacobi.

## Set the options

There are two ways, and they can be combined:

```cpp
double params[PARGEMSLR_IO_SIZE];
PargemslrSetDefaultParameterArray(params);
params[PARGEMSLR_IO_PRECOND_GLOBAL_PRECOND]   = kGemslrGlobalPrecondGeMSLR;
params[PARGEMSLR_IO_PREPOSS_GLOBAL_PARTITION] = 1;

ParallelGemslrClass<Matrix, Vector, double> precond;
precond.SetMatrix(A);
precond.SetWithParameterArray(params);
precond.SetIluDropTolB(1e-3);
```

- `SetWithParameterArray` sets every option, so call it before the setters. Without it the options
  have the [defaults](/guide/options/#list-of-options).
- All options must be set before the setup. Afterwards the setters return an error.
- All ranks must use the same options.

### Setting up again

To set up a preconditioner again with other options, clear it and give it the matrix and all options:

```cpp
params[PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL] = 1e-4;
precond.Clear();
precond.SetMatrix(A);
precond.SetWithParameterArray(params);
solver.Setup(x, b);
```

`solver` is the `FlexGmresClass` object that uses `precond`. It keeps its matrix and preconditioner, and
its own options can be changed at any time.

## Information about the setup

<!-- api: SRC/preconditioners/parallel_gemslr.hpp -->
```cpp
int PrintInfo();
int GetGlobalPrecondOption() const;
bool GetGlobalPartitionOption() const;
long int GetNumNonzeros(long int &nnz_bsolver, long int &nnz_lr);
```

- `PrintInfo` prints the table of the levels.
- `GetGlobalPrecondOption` and `GetGlobalPartitionOption` return the values that are used, which can
  differ from the options, for example with one rank.
- `GetNumNonzeros` gives the nonzeros of the ILU factors and of the low-rank corrections. All ranks
  must call it.

## Setters

The options with the setters of the class. The setters `SetB...` are for the local GeMSLR of the B
blocks. [Options](/guide/options/#list-of-options) explains the options and their defaults.

<table>
<thead><tr><th>Option</th><th>Setter</th></tr></thead>
<tbody>
<tr v-for="option in data.options.filter((option) => option.setters.length)" :key="option.name">
<td><code>{{ option.name }}</code></td>
<td><template v-for="(setter, i) in option.setters" :key="setter"><br v-if="i"><code>{{ setter }}</code></template></td>
</tr>
</tbody>
</table>

`print_level` is `SetPrintOption`, which all solvers have.

## Values

The setters and the parameter array take these constants for the options with names as values:

<table>
<thead><tr><th>Option</th><th>Value</th><th>Constant</th></tr></thead>
<tbody>
<template v-for="option in data.constants" :key="option.name">
<tr v-for="([value, constant], i) in option.values" :key="constant">
<td><code v-if="i === 0">{{ option.name }}</code></td>
<td><code>{{ value }}</code></td>
<td><code>{{ constant }}</code></td>
</tr>
</template>
</tbody>
</table>
