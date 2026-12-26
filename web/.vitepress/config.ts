import { type DefaultTheme, defineConfig } from "vitepress";
import { configureMarkdown, root, slugify } from "./markdown";
import { sharedPages } from "./pages";

// GitHub Pages serves the site at https://hitenze.github.io/pargemslr/.
// Set PARGEMSLR_BASE=/ to preview it at the root.
const base = `/${(process.env.PARGEMSLR_BASE ?? "pargemslr").replace(/^\/+|\/+$/g, "")}/`.replace(
    /^\/\/$/,
    "/",
);
const repository = "https://github.com/Hitenze/pargemslr";

type Page = [text: string, link: string];

function group(text: string, pages: Page[], collapsed = false): DefaultTheme.SidebarItem {
    return { text, collapsed, items: pages.map(([text, link]) => ({ text, link })) };
}

const guide: Page[] = [
    ["Getting started", "/guide/getting-started/"],
    ["Building", "/guide/building/"],
    ["Usage", "/guide/usage/"],
    ["Options", "/guide/options/"],
    ["Examples", "/guide/examples/"],
    ["Upgrade from 1.0", "/guide/upgrade/"],
];

const methods: Page[] = [
    ["Overview", "/methods/"],
    ["GeMSLR", "/methods/gemslr/"],
    ["Low-rank correction", "/methods/low-rank/"],
    ["Block Jacobi and ESCHUR", "/methods/schur/"],
    ["ILU factorizations", "/methods/ilu/"],
    ["Column matching", "/methods/matching/"],
    ["Partitioning and orderings", "/methods/partitioning/"],
    ["Flexible GMRES", "/methods/fgmres/"],
];

const interfaces: Page[] = [
    ["Overview", "/interfaces/"],
    ["C", "/interfaces/c/"],
    ["hypre", "/interfaces/hypre/"],
    ["MFEM", "/interfaces/mfem/"],
    ["PETSc", "/interfaces/petsc/"],
];

const reference: Page[] = [
    ["Overview", "/reference/"],
    ["Matrices and vectors", "/reference/matrices/"],
    ["Solvers and preconditioners", "/reference/solvers/"],
    ["Parallel GeMSLR", "/reference/gemslr/"],
    ["Parameter array", "/reference/parameter-array/"],
    ["Tests", "/reference/tests/"],
    ["Bibliography", "/reference/bibliography/"],
];

export default defineConfig({
    // The pages are in web/src, docs and three README files.
    srcDir: "..",
    srcExclude: [
        "{README,AGENTS}.md",
        "{build*,skills,web/node_modules}/**",
        "ParGeMSLR/{external,parmetis}/**",
    ],
    rewrites: { ...sharedPages, "web/src/:path*": ":path*" },
    base,
    cleanUrls: true,
    title: "ParGeMSLR",
    description:
        "Parallel multilevel Schur complement low-rank preconditioners for large sparse linear systems.",
    lang: "en-US",
    lastUpdated: true,
    head: [["link", { rel: "icon", href: `${base}logo.svg`, type: "image/svg+xml" }]],
    vite: {
        publicDir: `${root}/web/src/public`,
        // The shared pages are outside of web, where node_modules is.
        resolve: { alias: { vue: `${root}/web/node_modules/vue` } },
    },
    markdown: {
        math: false,
        anchor: { slugify },
        toc: { slugify },
        headers: { slugify },
        config: configureMarkdown,
    },
    themeConfig: {
        logo: "/logo.svg",
        nav: [
            { text: "Guide", link: "/guide/getting-started/", activeMatch: "^/guide/" },
            { text: "Methods", link: "/methods/", activeMatch: "^/methods/" },
            { text: "Interfaces", link: "/interfaces/", activeMatch: "^/interfaces/" },
            { text: "API", link: "/reference/", activeMatch: "^/reference/" },
        ],
        sidebar: [
            group("Guide", guide),
            group("Methods", methods),
            group("Interfaces", interfaces),
            group("C++ reference", reference),
        ],
        outline: [2, 3],
        search: { provider: "local" },
        socialLinks: [{ icon: "github", link: repository }],
        editLink: {
            pattern: `${repository}/edit/main/:path`,
            text: "Edit this page on GitHub",
        },
        footer: { message: `<a href="${repository}/blob/main/LICENSE">LGPL-2.1</a>` },
    },
});
