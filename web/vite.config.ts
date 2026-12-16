import { defineConfig, loadEnv } from "vite";

import { plainSupabaseUrl } from "./src/supabaseUrl";

// The site's settings come from the environment when it is built (README, "Website"). The
// Supabase URL also goes into index.html's content security policy, so it must be a plain URL,
// give or take what that policy ignores (src/supabaseUrl.ts).
export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  if (command === "build") {
    for (const name of ["VITE_SUPABASE_URL", "VITE_SUPABASE_PUBLISHABLE_KEY"]) {
      if (!env[name]) throw new Error(`Set ${name} to build the site (README, "Website").`);
    }
    if (plainSupabaseUrl(env.VITE_SUPABASE_URL ?? "") === null) {
      throw new Error(
        "VITE_SUPABASE_URL (the SUPABASE_URL secret) should look like https://<project ref>.supabase.co",
      );
    }
  }
  return {
    base: "./",
    build: { target: "es2022", sourcemap: false },
  };
});
