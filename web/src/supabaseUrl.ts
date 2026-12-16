/** The Supabase URL the site is built with (README, "Website") as a plain origin, or null if it
 * isn't one. Like the daily job (research/nvtrack/config.py), it allows spaces and line breaks
 * around the URL and slashes at its end. index.html's content security policy gets the URL as
 * it was given, and these are just what the policy ignores: it splits on such spaces, and a
 * source ending in a slash matches every path on its host. */
export function plainSupabaseUrl(value: string): string | null {
  const match = /^[\t\n\f\r ]*(https?:\/\/[A-Za-z0-9.-]+(?::[0-9]+)?)\/*[\t\n\f\r ]*$/.exec(value);
  return match?.[1] ?? null;
}
