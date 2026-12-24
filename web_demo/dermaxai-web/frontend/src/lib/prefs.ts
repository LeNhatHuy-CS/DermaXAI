// Tuỳ chọn hiển thị lưu trên máy: giao diện sáng / tối / theo hệ thống và ngôn ngữ.
import { useEffect, useState } from "react";
import { getLang, setLangValue, type Lang } from "./i18n";

export type Theme = "light" | "dark" | "system";
const THEME_KEY = "dermaxai.theme";
const media = window.matchMedia("(prefers-color-scheme: dark)");

export function getTheme(): Theme {
  const v = localStorage.getItem(THEME_KEY);
  return v === "light" || v === "dark" ? v : "system";
}

function apply(theme: Theme) {
  const dark = theme === "dark" || (theme === "system" && media.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
apply(getTheme());
media.addEventListener("change", () => apply(getTheme()));

const listeners = new Set<(t: Theme) => void>();
let animTimer = 0;
export function setTheme(theme: Theme) {
  localStorage.setItem(THEME_KEY, theme);
  // đổi màu nền / chữ mượt cả trang trong ~0,6 giây, núm công tắc vẫn trượt cùng lúc
  const root = document.documentElement;
  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    root.classList.add("theme-anim");
    window.clearTimeout(animTimer);
    animTimer = window.setTimeout(() => root.classList.remove("theme-anim"), 700);
  }
  apply(theme);
  listeners.forEach((fn) => fn(theme));
}

export function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, set] = useState(getTheme());
  useEffect(() => {
    listeners.add(set);
    return () => void listeners.delete(set);
  }, []);
  return [theme, setTheme];
}

export function isDark() {
  return document.documentElement.dataset.theme === "dark";
}

/** Đổi ngôn ngữ rồi tải lại trang để mọi chuỗi (kể cả hằng số ở cấp module) dùng ngôn ngữ mới. */
export function setLang(lang: Lang) {
  if (lang === getLang()) return;
  setLangValue(lang);
  window.location.reload();
}
export { getLang };
