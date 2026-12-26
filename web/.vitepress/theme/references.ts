// Every data/*.json file holds a list of entries; IDs must be unique.
const files = import.meta.glob<Reference[]>("./data/*.json", {
    eager: true,
    import: "default",
});

export type Author = { family: string; given: string };
export type Reference = {
    id: string;
    type: "book" | "article" | "report" | "paper-conference";
    title: string;
    author: Author[];
    year: number;
    edition?: string;
    publisher?: string;
    container?: string;
    volume?: string;
    issue?: string;
    page?: string;
    DOI?: string;
    fulltext?: string;
};

const references = new Map<string, Reference>();
for (const reference of Object.values(files).flat()) {
    if (references.has(reference.id)) {
        throw new Error(`Duplicate bibliography ID: ${reference.id}`);
    }
    references.set(reference.id, reference);
}

export const allReferences = [...references.values()].sort(
    (a, b) =>
        a.author[0].family.localeCompare(b.author[0].family) ||
        a.year - b.year,
);

export function getReference(id: string): Reference {
    const reference = references.get(id);
    if (!reference) throw new Error(`Unknown bibliography ID: ${id}`);
    return reference;
}

const authorList = new Intl.ListFormat("en-US", {
    style: "long",
    type: "conjunction",
});

export function formatAuthors(authors: Author[]): string {
    return authorList.format(
        authors.map(({ family, given }) => {
            const initials = given
                .split(/\s+/u)
                .map((name) =>
                    name.endsWith(".")
                        ? name
                        : name
                              .split("-")
                              .map((part) => `${Array.from(part)[0]}.`)
                              .join("-"),
                )
                .join(" ");
            return `${family}, ${initials}`;
        }),
    );
}

export function formatPages(page?: string): string {
    return page ? page.replaceAll("-", "–") : "";
}
