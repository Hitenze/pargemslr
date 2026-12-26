// The options of the C interface with their entries in the parameter array and
// the setters of ParallelGemslrClass, read from the source.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const source = resolve(import.meta.dirname, "../../../ParGeMSLR/SRC");
const interfaceFile = resolve(source, "interface/pargemslr_c.cpp");
const gemslrFile = resolve(source, "preconditioners/parallel_gemslr.hpp");

export interface Option {
    name: string;
    help: string;
    entries: string[];
    setters: string[];
}

export interface Constants {
    name: string;
    values: [value: string, constant: string][];
}

declare const data: { options: Option[]; constants: Constants[] };
export { data };

function match(text: string, pattern: RegExp): string {
    const found = pattern.exec(text);
    if (!found) throw new Error(`options.data.ts: no match for ${pattern}`);
    return found[1];
}

// member of ParallelGemslrClass -> its setters
function readSetters(header: string): Map<string, string[]> {
    const setters = new Map<string, string[]>();
    const pattern =
        /int\s+(Set\w+)\s*\(\s*\w+ \w+\s*\)\s*\{((?:(?!\n      \})[\s\S])*)\n      \}/g;
    for (const [, setter, body] of header.matchAll(pattern)) {
        for (const [, member] of body.matchAll(/this->([\w.]+)\s*=[^=]/g)) {
            setters.set(member, [...(setters.get(member) ?? []), setter]);
        }
    }
    return setters;
}

export default {
    watch: [interfaceFile, gemslrFile],
    load() {
        const code = readFileSync(interfaceFile, "utf8");
        const headerFile = readFileSync(gemslrFile, "utf8");
        const header = match(headerFile, /(class ParallelGemslrClass\s*:[\s\S]*)/);
        const members = readSetters(header);
        const setterOf = new Map<string, string[]>();
        const body = match(
            header,
            /int SetWithParameterArray\(double \*params\)([\s\S]*?)\n      \}/,
        );
        for (const [, member, entry] of body.matchAll(
            /this->([\w.]+)\s*=[^;\n]*params\[(PARGEMSLR_IO_\w+)\]/g,
        )) {
            const names = members.get(member);
            if (names) setterOf.set(entry, [...(setterOf.get(entry) ?? []), names[0]]);
        }
        for (const [, setter, entry] of body.matchAll(
            /(Set\w+)\((?:\(int\))?params\[(PARGEMSLR_IO_\w+)\]/g,
        )) {
            setterOf.set(entry, [setter === "SetOption" ? "SetMatchingOption" : setter]);
        }

        const values = new Map<string, Constants["values"]>();
        for (const [, name, list] of code.matchAll(
            /const OptionValue (\w+)\[\] = \{([\s\S]*?)\{NULL, 0\}\}/g,
        )) {
            values.set(
                name,
                [...list.matchAll(/\{"(\w+)", (\w+)\}/g)].map((m) => [m[1], m[2]]),
            );
        }

        const options: Option[] = [];
        const constants: Constants[] = [];
        const table = match(code, /const OptionEntry kOptions\[\] = \{([\s\S]*?)\n   \};/);
        for (const [, name, list, slots, help] of table.matchAll(
            /\{"(\w+)", \w+, \w+, (\w+), "[^"]*",\s*\{([^}]*)\},\s*"([^"]*)"\}/g,
        )) {
            const entries = [...slots.matchAll(/(SLOT|SLOT_BOTH)\((\w+)\)/g)].flatMap(
                ([, kind, slot]) =>
                    kind === "SLOT"
                        ? [`PARGEMSLR_IO_${slot}`]
                        : [`PARGEMSLR_IO_${slot}_GLOBAL`, `PARGEMSLR_IO_${slot}_LOCAL`],
            );
            // ilu_droptol, ilu_max_row_nnz and ilu_lfil set several other options
            if (entries.length > 2) continue;
            const setters = entries.flatMap((entry) => setterOf.get(entry) ?? []);
            options.push({ name, help, entries, setters });
            const named = (values.get(list) ?? []).filter(([, constant]) => constant.startsWith("k"));
            if (named.length) constants.push({ name, values: named });
        }
        return { options, constants };
    },
};
