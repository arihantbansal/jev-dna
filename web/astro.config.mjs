import { fileURLToPath } from "node:url";
import { defineConfig } from "astro/config";

const repo = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));

// The app imports the committed data and logo straight from the repo, so there is no copy to drift.
// `astro dev` may read only this app and those files (same set that ends up in dist/).
export default defineConfig({
  vite: {
    server: {
      fs: {
        allow: [
          repo("web"),
          repo("data/dna_index.json"),
          repo("data/demo_traces.json"),
          repo("data/atlas.json"),
          repo("data/sprites.png"),
          repo("data/lucide"),
          repo("assets/typesafe_logo.png"),
        ],
      },
    },
  },
});
