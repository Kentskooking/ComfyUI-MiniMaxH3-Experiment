import { registerHooks } from "node:module";

export const app = {};
export const api = {};

// Substitute only ComfyUI's browser globals. Load the pack's real ES module graph.
registerHooks({
    resolve(specifier, context, nextResolve) {
        if (specifier === "../../scripts/app.js" || specifier === "../../scripts/api.js") {
            return { url: import.meta.url, shortCircuit: true };
        }
        return nextResolve(specifier, context);
    },
});
