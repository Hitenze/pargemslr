import DefaultTheme from "vitepress/theme";
import type { Theme } from "vitepress";
import "katex/dist/katex.min.css";
import "./custom.css";
import Bibliography from "./components/Bibliography.vue";
import References from "./components/References.vue";

export default {
    extends: DefaultTheme,
    enhanceApp({ app }) {
        app.component("References", References);
        app.component("Bibliography", Bibliography);
    },
} satisfies Theme;
