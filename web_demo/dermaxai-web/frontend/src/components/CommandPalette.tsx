// Tìm nhanh (Ctrl+K / ⌘K): ca khám, hồ sơ, người dùng và các trang, chọn bằng bàn phím.
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { ROLE_VI, caseStatus } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { t as tr } from "../lib/i18n";
import { Icon, type IconName } from "./ui";

interface Hit {
  key: string;
  group: string;
  icon: IconName;
  title: string;
  sub?: string;
  to: string;
}
interface SearchOut {
  cases: { id: number; code: string; status: string; patient_name: string }[];
  records: { id: number; record_no: string; patient_name: string }[];
  users: { id: number; full_name: string; email: string; role: string }[];
}

export function usePageLinks(): Hit[] {
  const { user } = useAuth();
  if (!user) return [];
  const g = tr("Trang");
  const common: Hit[] = [
    { key: "p-settings", group: g, icon: "settings", title: tr("Cài đặt tài khoản"), to: "/settings" },
    { key: "p-notif", group: g, icon: "bell", title: tr("Thông báo"), to: "/notifications" },
  ];
  if (user.role === "patient")
    return [
      { key: "p-cases", group: g, icon: "cases", title: tr("Ca của tôi"), to: "/patient" },
      { key: "p-new", group: g, icon: "plus", title: tr("Gửi ca mới"), to: "/patient/cases/new" },
      { key: "p-rec", group: g, icon: "record", title: tr("Hồ sơ của tôi"), to: "/patient/record" },
      ...common,
    ];
  const samples: Hit[] = user.demo_mode === false ? [] : [{ key: "p-demo", group: g, icon: "samples", title: tr("Ca mẫu Derm7pt"), to: "/demo-cases" }];
  const research: Hit[] = [
    ...samples,
    { key: "p-models", group: g, icon: "models", title: tr("So sánh mô hình"), to: "/models" },
    { key: "p-stats", group: g, icon: "stats", title: tr("Thống kê"), to: "/stats" },
    { key: "p-records", group: g, icon: "record", title: tr("Hồ sơ bệnh án"), to: "/records" },
    { key: "p-newrec", group: g, icon: "plus", title: tr("Tạo hồ sơ"), to: "/records/new" },
  ];
  if (user.role === "doctor") return [{ key: "p-list", group: g, icon: "cases", title: tr("Danh sách ca"), to: "/doctor" }, ...research, ...common];
  return [
    { key: "p-users", group: g, icon: "users", title: tr("Người dùng"), to: "/admin/users" },
    { key: "p-acases", group: g, icon: "folder", title: tr("Ca khám"), to: "/admin/cases" },
    { key: "p-audit", group: g, icon: "audit", title: tr("Nhật ký"), to: "/admin/audit" },
    ...research,
    ...common,
  ];
}

export default function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const pages = usePageLinks();
  const [q, setQ] = useState("");
  const [found, setFound] = useState<SearchOut | null>(null);
  const [doneFor, setDoneFor] = useState(""); // câu tìm gần nhất đã có trả lời; khác với ô nhập nghĩa là còn đang tìm
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQ("");
      setFound(null);
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  useEffect(() => {
    if (!open || q.trim().length < 2) return setFound(null);
    let alive = true;
    const id = setTimeout(() => {
      api<SearchOut>("/search", { query: { q } })
        .then((d) => alive && setFound(d))
        .catch(() => undefined)
        .finally(() => alive && setDoneFor(q));
    }, 180);
    return () => {
      alive = false;
      clearTimeout(id);
    };
  }, [q, open]);

  const hits = useMemo<Hit[]>(() => {
    const needle = q.trim().toLowerCase();
    const pageHits = pages.filter((p) => !needle || p.title.toLowerCase().includes(needle));
    const caseTo = (id: number) => (user?.role === "patient" ? `/patient/cases/${id}` : `/doctor/cases/${id}`);
    const out: Hit[] = [];
    for (const c of found?.cases ?? [])
      out.push({ key: `c${c.id}`, group: tr("Ca khám"), icon: "cases", title: `${c.code} · ${c.patient_name}`, sub: caseStatus(c.status, user?.role === "patient"), to: caseTo(c.id) });
    for (const r of found?.records ?? []) out.push({ key: `r${r.id}`, group: tr("Hồ sơ bệnh án"), icon: "record", title: `${r.record_no} · ${r.patient_name}`, to: `/records/${r.id}` });
    for (const u of found?.users ?? [])
      out.push({ key: `u${u.id}`, group: tr("Người dùng"), icon: "user", title: u.full_name, sub: `${ROLE_VI[u.role]} · ${u.email}`, to: `/admin/users?q=${encodeURIComponent(u.email)}` });
    return [...out, ...pageHits].slice(0, 14);
  }, [found, pages, q, user]);

  useEffect(() => setActive(0), [hits.length]);
  if (!open) return null;

  function go(h: Hit | undefined) {
    if (!h) return;
    onClose();
    navigate(h.to);
  }

  let lastGroup = "";
  return (
    <div className="modal-backdrop palette-backdrop" onMouseDown={onClose}>
      <div className="palette" role="dialog" aria-modal="true" aria-label={tr("Tìm nhanh")} onMouseDown={(e) => e.stopPropagation()}>
        <div className="palette-input">
          <Icon name="search" size={18} />
          <input
            ref={inputRef}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder={tr("Tìm ca, hồ sơ, người dùng hoặc trang")}
            aria-label={tr("Tìm nhanh")}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setActive((a) => Math.min(a + 1, hits.length - 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setActive((a) => Math.max(a - 1, 0));
              } else if (e.key === "Enter") go(hits[active]);
              else if (e.key === "Escape") onClose();
            }}
          />
          <kbd>Esc</kbd>
        </div>
        <ul className="palette-list" role="listbox">
          {hits.length === 0 && <li className="palette-empty">{q.trim().length >= 2 && doneFor !== q ? tr("Đang tìm…") : tr("Không tìm thấy kết quả")}</li>}
          {hits.map((h, i) => {
            const head = h.group !== lastGroup ? h.group : null;
            lastGroup = h.group;
            return (
              <li key={h.key}>
                {head && <div className="palette-group">{head}</div>}
                <button role="option" aria-selected={i === active} className={i === active ? "is-active" : ""} onMouseEnter={() => setActive(i)} onClick={() => go(h)}>
                  <Icon name={h.icon} />
                  <span className="palette-title">{h.title}</span>
                  {h.sub && <span className="faint small">{h.sub}</span>}
                </button>
              </li>
            );
          })}
        </ul>
        <div className="palette-foot faint small">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> {tr("chọn")}
          </span>
          <span>
            <kbd>Enter</kbd> {tr("mở")}
          </span>
        </div>
      </div>
    </div>
  );
}
