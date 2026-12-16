/** The codes an authenticator app shows (RFC 6238, as Supabase uses it: HMAC-SHA1, a new
 * 6-digit code every 30 seconds), worked out here so the test can sign in with both factors. */

const STEP_MS = 30_000;
const BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

function decode(secret: string): Uint8Array<ArrayBuffer> {
  const bytes: number[] = [];
  let bits = 0;
  let value = 0;
  for (const char of secret.replace(/[\s=]/g, "").toUpperCase()) {
    const digit = BASE32.indexOf(char);
    if (digit < 0) throw new Error(`the key isn't base32: ${JSON.stringify(char)}`);
    value = ((value << 5) | digit) & 0xffff;
    bits += 5;
    if (bits >= 8) {
      bits -= 8;
      bytes.push((value >>> bits) & 0xff);
    }
  }
  return new Uint8Array(bytes);
}

/** The code for the 30-second window ``window`` (the time in ms over 30,000, rounded down). */
export async function code(secret: string, window: number): Promise<string> {
  const counter = new DataView(new ArrayBuffer(8));
  counter.setUint32(0, Math.floor(window / 2 ** 32));
  counter.setUint32(4, window >>> 0);
  const key = await crypto.subtle.importKey(
    "raw",
    decode(secret),
    { name: "HMAC", hash: "SHA-1" },
    false,
    ["sign"],
  );
  const mac = new Uint8Array(await crypto.subtle.sign("HMAC", key, counter.buffer));
  const at = (mac[19] ?? 0) & 0x0f;
  const number =
    (((mac[at] ?? 0) & 0x7f) << 24) |
    ((mac[at + 1] ?? 0) << 16) |
    ((mac[at + 2] ?? 0) << 8) |
    (mac[at + 3] ?? 0);
  return String(number % 1_000_000).padStart(6, "0");
}

/** A code with at least 5 seconds to run, from a window after ``after``: Supabase may refuse a
 * code it has already taken. */
export async function freshCode(
  secret: string,
  after = -1,
): Promise<{ readonly code: string; readonly window: number }> {
  for (;;) {
    const now = Date.now();
    const window = Math.floor(now / STEP_MS);
    const left = (window + 1) * STEP_MS - now;
    if (window > after && left > 5_000) return { code: await code(secret, window), window };
    await new Promise((resolve) => setTimeout(resolve, left + 250));
  }
}

/** A code no authenticator would show now: not the code of this window or the ones either
 * side, which Supabase also accepts. */
export async function wrongCode(secret: string): Promise<string> {
  const window = Math.floor(Date.now() / STEP_MS);
  const near = new Set(
    await Promise.all([window - 1, window, window + 1, window + 2].map((w) => code(secret, w))),
  );
  for (const candidate of ["000000", "111111", "222222", "333333", "444444", "555555"]) {
    if (!near.has(candidate)) return candidate;
  }
  throw new Error("every candidate is a real code");
}
