// Thông báo trong hệ thống (mục 9 của đặc tả): ca được nhận, có kết luận, tài khoản được duyệt...
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { Notification } from "../api/types";
import { Button, Empty, ErrorBox, PageHeader, Panel, Spinner } from "../components/ui";
import { dateVi } from "../i18n/vi";
import { useAuth } from "../lib/auth";
import { useApi } from "../lib/hooks";
import { t as tr, tServer } from "../lib/i18n";

export default function Notifications() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const { data, error, loading, reload, setData } = useApi<{ items: Notification[]; unread: number }>("/notifications", { limit: 100 });
  const unread = data?.items.filter((n) => !n.is_read).length ?? 0;

  async function open(n: Notification) {
    if (!n.is_read) {
      api(`/notifications/${n.id}/read`, { method: "POST" }).catch(() => undefined);
      setData((d) => d && { ...d, items: d.items.map((x) => (x.id === n.id ? { ...x, is_read: true } : x)) });
    }
    if (n.case_id) navigate(user?.role === "patient" ? `/patient/cases/${n.case_id}` : `/doctor/cases/${n.case_id}`);
  }

  async function readAll() {
    await api("/notifications/read-all", { method: "POST" });
    reload();
  }

  return (
    <main className="main main-narrow">
      <PageHeader title={tr("Thông báo")} actions={unread > 0 && <Button size="sm" variant="ghost" onClick={readAll}>{tr("Đánh dấu đã đọc tất cả")}</Button>} />
      {error && <ErrorBox message={error} onRetry={reload} />}
      <Panel flush>
        {loading && !data ? (
          <Spinner />
        ) : !data || data.items.length === 0 ? (
          <Empty title={tr("Chưa có thông báo")} />
        ) : (
          <ul className="notif-list">
            {data.items.map((n) => (
              <li key={n.id}>
                <button className={`notif ${n.is_read ? "" : "is-unread"}`} onClick={() => open(n)}>
                  <span className="notif-dot" aria-hidden />
                  <span className="notif-body">
                    <strong>{tServer(n.title)}</strong>
                    {n.body && <span className="muted small">{tServer(n.body)}</span>}
                  </span>
                  <span className="faint small">{dateVi(n.created_at, true)}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </main>
  );
}
