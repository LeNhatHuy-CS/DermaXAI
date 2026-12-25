// S-16 Nhật ký hệ thống (UC-17): mọi thao tác quan trọng, có lọc theo hành động, người dùng, ngày.
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Empty, ErrorBox, Modal, PageHeader, Pager, Panel, Spinner } from "../components/ui";
import { ROLE_VI, dateVi } from "../i18n/vi";
import { useApi } from "../lib/hooks";
import { t as tr } from "../lib/i18n";

interface LogRow {
  id: number;
  created_at: string;
  user_id: number | null;
  user_name: string | null;
  role: string | null;
  action: string;
  target_type: string | null;
  target_id: number | null;
  detail: Record<string, unknown> | null;
  ip: string | null;
}

// Mọi mã backend ghi qua audit() phải có nhãn ở đây (backend/tests/test_english.py kiểm).
export const ACTION_VI: Record<string, string> = {
  account_delete: tr("Tự xoá tài khoản"),
  ai_analyze: tr("AI phân tích ảnh"),
  ai_error: tr("Lỗi AI"),
  avatar_update: tr("Đổi ảnh đại diện"),
  case_assign: tr("Giao ca"),
  case_cancel: tr("Huỷ ca"),
  case_claim: tr("Nhận ca"),
  case_create: tr("Tạo ca"),
  case_export: tr("Xuất danh sách ca"),
  concept_update: tr("Sửa khái niệm"),
  demo_case_create: tr("Tạo ca mẫu"),
  image_upload: tr("Tải ảnh"),
  login_failed: tr("Đăng nhập sai"),
  login_locked: tr("Khoá đăng nhập"),
  login_success: tr("Đăng nhập"),
  logout_all: tr("Đăng xuất mọi thiết bị"),
  password_change: tr("Đổi mật khẩu"),
  password_reset: tr("Đặt mật khẩu mới"),
  password_reset_request: tr("Quên mật khẩu"),
  permission_denied: tr("Truy cập bị từ chối"),
  profile_update: tr("Sửa hồ sơ"),
  record_create: tr("Lập bệnh án"),
  record_delete: tr("Xoá bệnh án"),
  record_export: tr("Xuất bệnh án"),
  record_update: tr("Sửa bệnh án"),
  register_doctor: tr("Bác sĩ đăng ký"),
  register_patient: tr("Bệnh nhân đăng ký"),
  report_draft: tr("Lưu nháp kết luận"),
  report_sign: tr("Ký kết luận"),
  user_approve: tr("Duyệt bác sĩ"),
  user_create: tr("Tạo tài khoản"),
  user_lock: tr("Khoá tài khoản"),
  user_unlock: tr("Mở khoá tài khoản"),
  user_reject: tr("Từ chối bác sĩ"),
  user_reset_password: tr("Đặt lại mật khẩu"),
  user_update: tr("Sửa thông tin người dùng"),
  user_delete: tr("Xoá tài khoản"),
};

const TARGET_VI: Record<string, string> = { user: tr("Người dùng"), case: tr("Ca"), record: tr("Bệnh án"), image: tr("Ảnh") };

const TONE: Record<string, "danger" | "warn" | "ok" | "accent" | "neutral"> = {
  permission_denied: "danger",
  login_failed: "warn",
  login_locked: "danger",
  ai_error: "danger",
  report_sign: "ok",
  concept_update: "accent",
};

export default function AdminAudit() {
  const [action, setAction] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [page, setPage] = useState(1);
  const [open, setOpen] = useState<LogRow | null>(null);
  const { data, error, loading, reload } = useApi<{ items: LogRow[]; total: number; page: number; page_size: number; actions: string[] }>(
    "/admin/audit-logs",
    { action, date_from: from, date_to: to, page, page_size: 50 },
  );

  return (
    <main className="main">
      <PageHeader title={tr("Nhật ký hệ thống")} sub={tr("Ghi lại đăng nhập, thao tác trên ca, sửa khái niệm, ký kết luận và các lần truy cập bị từ chối.")} />
      {error && <ErrorBox message={error} onRetry={reload} />}
      <Panel flush>
        <div className="toolbar">
          <select className="select select-auto" value={action} onChange={(e) => { setAction(e.target.value); setPage(1); }}>
            <option value="">{tr("Mọi hành động")}</option>
            {(data?.actions ?? []).map((a) => <option key={a} value={a}>{ACTION_VI[a] ?? a}</option>)}
          </select>
          <label className="row small muted">{tr("Từ")} <input className="input" type="date" value={from} onChange={(e) => { setFrom(e.target.value); setPage(1); }} /></label>
          <label className="row small muted">{tr("đến")} <input className="input" type="date" value={to} onChange={(e) => { setTo(e.target.value); setPage(1); }} /></label>
        </div>
        {loading && !data ? (
          <Spinner />
        ) : !data || data.items.length === 0 ? (
          <Empty title={tr("Không có dòng nhật ký nào")} />
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>{tr("Thời gian")}</th>
                  <th>{tr("Người dùng")}</th>
                  <th>{tr("Hành động")}</th>
                  <th>{tr("Đối tượng")}</th>
                  <th>IP</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((r) => (
                  <tr key={r.id}>
                    <td className="small mono">{dateVi(r.created_at, true)}</td>
                    <td>
                      {r.user_name ?? <span className="faint">{tr("Khách")}</span>}
                      {r.role && <div className="faint small">{ROLE_VI[r.role]}</div>}
                    </td>
                    <td><Badge tone={TONE[r.action] ?? "neutral"}>{ACTION_VI[r.action] ?? r.action}</Badge></td>
                    <td className="small">
                      {r.target_type === "case" && r.target_id ? (
                        <Link to={`/doctor/cases/${r.target_id}`}>{tr("Ca")} #{r.target_id}</Link>
                      ) : r.target_type ? (
                        <span>{TARGET_VI[r.target_type] ?? r.target_type}{r.target_id != null && ` #${r.target_id}`}</span>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="mono small faint">{r.ip ?? "—"}</td>
                    <td className="cell-end">
                      {r.detail && <button className="link-btn small" onClick={() => setOpen(r)}>{tr("Chi tiết")}</button>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      {data && <Pager page={data.page} pageSize={data.page_size} total={data.total} onPage={setPage} />}
      <Modal title={open ? ACTION_VI[open.action] ?? open.action : ""} open={!!open} onClose={() => setOpen(null)} wide>
        <pre className="code-block">{JSON.stringify(open?.detail, null, 2)}</pre>
      </Modal>
    </main>
  );
}
