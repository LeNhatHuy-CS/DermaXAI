// Đa ngôn ngữ (Việt / Anh). Chuỗi gốc là tiếng Việt; t() tra bản tiếng Anh trong i18n/en.ts, thiếu thì giữ nguyên.
// Đổi ngôn ngữ dựng lại toàn bộ cây React (xem PrefsProvider), nên t() dùng được cả ngoài component.
import { EN } from "../i18n/en";

export type Lang = "vi" | "en";
const KEY = "dermaxai.lang";

function initial(): Lang {
  const saved = localStorage.getItem(KEY);
  if (saved === "vi" || saved === "en") return saved;
  return "vi";
}

let lang: Lang = initial();
document.documentElement.lang = lang;

export function getLang(): Lang {
  return lang;
}

export function setLangValue(next: Lang) {
  lang = next;
  localStorage.setItem(KEY, next);
  document.documentElement.lang = next;
}

/** Dịch một chuỗi tiếng Việt; {name} trong chuỗi được thay bằng vars.name. */
export function t(vi: string, vars?: Record<string, string | number | null | undefined>): string {
  let out = lang === "en" ? EN[vi] ?? EN[vi.trim()] ?? vi : vi;
  if (vars) for (const [k, v] of Object.entries(vars)) out = out.split(`{${k}}`).join(String(v ?? ""));
  return out;
}

/** Bọc một bảng mã → nhãn tiếng Việt để mọi lần đọc đều đi qua t(). */
export function translated<T extends Record<string, string>>(table: T): T {
  return new Proxy(table, {
    get(target, key) {
      const value = Reflect.get(target, key);
      return typeof value === "string" ? t(value) : value;
    },
  });
}

export function locale(): string {
  return lang === "en" ? "en-GB" : "vi-VN";
}
