/** The site's settings, fixed when it is built (README, "Website"). The publishable key is
 * meant to be public: the database's row-level security decides what it can reach. */

import { plainSupabaseUrl } from "./supabaseUrl";

const repository = (import.meta.env.VITE_GITHUB_REPOSITORY ?? "").trim();

export const SUPABASE_URL = plainSupabaseUrl(import.meta.env.VITE_SUPABASE_URL ?? "") ?? "";
export const SUPABASE_KEY = (import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY ?? "").trim();
export const CONFIGURED = SUPABASE_URL !== "" && SUPABASE_KEY !== "";

/** owner/name on GitHub, for links to the reports and the ledger's public anchor. */
export const REPOSITORY = /^[\w.-]+\/[\w.-]+$/.test(repository) ? repository : null;
export const DOCS_URL = REPOSITORY === null ? null : `https://github.com/${REPOSITORY}/blob/main/`;
export const ANCHOR_URL =
  REPOSITORY === null ? null : `https://raw.githubusercontent.com/${REPOSITORY}/ledger/anchor.json`;
