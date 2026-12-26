<script setup>
import { data } from "../options.data";
</script>

# Parameter array

The parameter array has one `double` for each option. `PargemslrSetDefaultParameterArray` fills it
with the defaults, and `SetWithParameterArray` passes it to a solver or a preconditioner:

```cpp
double params[PARGEMSLR_IO_SIZE];
PargemslrSetDefaultParameterArray(params);
params[PARGEMSLR_IO_ILU_DROPTOL_B_GLOBAL] = 1e-3;
precond.SetWithParameterArray(params);
solver.SetWithParameterArray(params);
```

Entries that end with `_LOCAL` belong to the local GeMSLR of the B blocks, those with `_GLOBAL` to
the parallel one. An option of the interfaces or of an `inputs` file sets both. Values with names
are the [constants](/reference/gemslr/#values) of the class.

## Preconditioner

<table>
<thead><tr><th>Option</th><th>Meaning</th><th>Entries</th></tr></thead>
<tbody>
<tr v-for="option in data.options" :key="option.name">
<td><code>{{ option.name }}</code></td>
<td>{{ option.help }}</td>
<td><template v-for="(entry, i) in option.entries" :key="entry"><br v-if="i"><code><template v-for="part in entry.match(/[^_]+_?/g)">{{ part }}<wbr></template></code></template></td>
</tr>
</tbody>
</table>

## FGMRES

| Option | Entry |
|---|---|
| `kdim` | `PARGEMSLR_IO_SOLVER_KDIM` |
| `maxits` | `PARGEMSLR_IO_SOLVER_MAXITS` |
| `tol` | `PARGEMSLR_IO_SOLVER_TOL` |
| `absolute_tol` | `PARGEMSLR_IO_SOLVER_ATOL` |

## Other entries

| Entry | Default | Meaning |
|---|---|---|
| `PARGEMSLR_IO_PREPOSS_VTXSEP_GLOBAL`, `_LOCAL` | 1 | Reduce the interface to a vertex separator. |
| `PARGEMSLR_IO_PREPOSS_KMIN_GLOBAL`, `_LOCAL` | 1 | Smallest number of subdomains on a level. |
| `PARGEMSLR_IO_PREPOSS_KFACTOR_GLOBAL`, `_LOCAL` | 1 | The number of subdomains is divided by this factor from one level to the next. |
| `PARGEMSLR_IO_LR_RAND_INIT_GUESS` | 1 | Random start vectors in the low-rank setup. With 0 the start vector is constant. |
