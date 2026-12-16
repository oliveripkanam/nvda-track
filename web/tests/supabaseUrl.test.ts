import { describe, expect, it } from "vitest";

import { plainSupabaseUrl } from "../src/supabaseUrl";

describe("the Supabase URL", () => {
  it("keeps a plain URL as it is", () => {
    expect(plainSupabaseUrl("https://abcdefghijklmnopqrst.supabase.co")).toBe("https://abcdefghijklmnopqrst.supabase.co");
    expect(plainSupabaseUrl("http://127.0.0.1:54321")).toBe("http://127.0.0.1:54321");
  });

  it("drops what the daily job drops: spaces and line breaks around it, slashes at its end", () => {
    for (const given of ["https://abc.supabase.co/", "https://abc.supabase.co//", " https://abc.supabase.co\n", "\thttps://abc.supabase.co/\r\n"]) {
      expect(plainSupabaseUrl(given)).toBe("https://abc.supabase.co");
    }
  });

  it("refuses anything the content security policy would read differently", () => {
    for (const bad of [
      "",
      " ",
      "abc.supabase.co",
      "ftp://abc.supabase.co",
      "https://",
      "https://abc.supabase.co:",
      "https://abc.supabase.co/rest/v1",
      "https://abc.supabase.co?x",
      'https://abc.supabase.co"',
      "https://abc.supabase.co ",
      "https://abc.supabase.co https://evil.example",
    ]) {
      expect(plainSupabaseUrl(bad)).toBeNull();
    }
  });
});
