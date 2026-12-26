import { existsSync } from "node:fs";
import { dirname, posix, relative, resolve } from "node:path";
import { katex } from "@mdit/plugin-katex";
import type MarkdownIt from "markdown-it";
import { sharedPages } from "./pages";

export const root = resolve(import.meta.dirname, "../..");
const github = "https://github.com/Hitenze/pargemslr/blob/main/";

// The anchors of GitHub, so that a link works in both places.
export function slugify(text: string): string {
    return text
        .trim()
        .toLowerCase()
        .replace(/[^\p{L}\p{N}\s_-]/gu, "")
        .replace(/\s/g, "-");
}

function siteLink(href: string, folder: string): string {
    if (/^([a-z]+:|#|\/)/.test(href)) return href;
    const [path, hash] = href.split("#");
    const file = posix.join(folder, path);
    if (!existsSync(resolve(root, file))) throw new Error(`${folder}: no file for the link ${href}`);
    const page = sharedPages[file] ?? (file.startsWith("web/src/") ? file.slice(8) : undefined);
    const target = page ? `/${dirname(page)}/` : github + file;
    return hash ? `${target}#${hash}` : target;
}

// A <picture> follows the system. Two images follow the switch of the site.
function themeImages(html: string): string {
    const picture =
        /<picture>\s*<source[^>]*srcset="([^"]*)"[^>]*>\s*<img alt="([^"]*)" src="([^"]*)">\s*<\/picture>/;
    return html.replace(
        picture,
        (_, dark, alt, light) =>
            `<img class="only-light" alt="${alt}" src="./${light}"><img class="only-dark" alt="${alt}" src="./${dark}">`,
    );
}

// The shared pages start with a list of their sections. The site has it at the side.
function dropContents(tokens: any[]): void {
    const first = tokens.findIndex((token) => token.type === "bullet_list_open");
    const last = tokens.findIndex((token) => token.type === "bullet_list_close");
    if (first < 0 || last < first) return;
    const list = tokens.slice(first, last + 1).filter((token) => token.type === "inline");
    if (list.every((token) => /^\[[^\]]*\]\(#[^)]*\)$/.test(token.content))) {
        tokens.splice(first, last - first + 1);
    }
}

export function configureMarkdown(md: MarkdownIt): void {
    md.use(katex);
    md.core.ruler.push("pargemslr", ({ tokens, env }) => {
        const path: string | undefined = env.realPath ?? env.path;
        if (!path) return;
        for (const token of tokens) {
            // ```math is the display formula of GitHub
            if (token.type === "fence" && token.info.trim() === "math") {
                token.type = "math_block";
                token.tag = "math";
            }
        }
        // The links of the pages in web/src start at the root of the repository.
        const file = relative(root, path);
        const folder = file in sharedPages ? posix.dirname(file) : ".";
        if (file in sharedPages) dropContents(tokens);
        for (const token of tokens) {
            if (token.type === "html_block") token.content = themeImages(token.content);
            for (const child of token.children ?? []) {
                if (child.type !== "link_open") continue;
                child.attrSet("href", siteLink(child.attrGet("href")!, folder));
            }
        }
    });
}
