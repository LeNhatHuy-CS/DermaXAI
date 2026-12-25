import { lazy, Suspense, type ReactNode } from "react";
import { BrowserRouter, Link, Navigate, Route, Routes } from "react-router-dom";
import { STATIC_SITE } from "./api/client";
import { t as tr } from "./lib/i18n";
import type { Role } from "./api/types";
import Layout from "./components/Layout";
import AuthLayout from "./components/AuthLayout";
import { ForgotPassword, ResetPassword, TemporaryPassword } from "./pages/ForgotPassword";
import Login from "./pages/Login";
import Register from "./pages/Register";
import { Spinner } from "./components/ui";
import { AuthProvider, homeFor, useAuth } from "./lib/auth";

const Landing = lazy(() => import("./pages/Landing"));
const PatientHome = lazy(() => import("./pages/PatientHome"));
const PatientNewCase = lazy(() => import("./pages/PatientNewCase"));
const PatientCase = lazy(() => import("./pages/PatientCase"));
const DoctorHome = lazy(() => import("./pages/DoctorHome"));
const ExamCase = lazy(() => import("./pages/ExamCase"));
const ModelsPage = lazy(() => import("./pages/ModelsPage"));
const StatsPage = lazy(() => import("./pages/StatsPage"));
const DemoCases = lazy(() => import("./pages/DemoCases"));
const AdminUsers = lazy(() => import("./pages/AdminUsers"));
const AdminAudit = lazy(() => import("./pages/AdminAudit"));
const AdminCases = lazy(() => import("./pages/AdminCases"));
const Notifications = lazy(() => import("./pages/Notifications"));
const Settings = lazy(() => import("./pages/Settings"));
const Dashboard = lazy(() => import("./pages/Dashboard"));
const RecordsList = lazy(() => import("./pages/Records").then((m) => ({ default: m.RecordsList })));
const RecordNew = lazy(() => import("./pages/Records").then((m) => ({ default: m.RecordNew })));
const RecordDetail = lazy(() => import("./pages/Records").then((m) => ({ default: m.RecordDetail })));

function RequireRole({ roles, children }: { roles?: Role[]; children: ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) return <Spinner />;
  if (!user) return <Navigate to="/login" replace />;
  if (user.settings?.must_change_password) return <Navigate to="/change-password" replace />;
  if (roles && !roles.includes(user.role)) return <Navigate to={homeFor(user.role)} replace />;
  return <>{children}</>;
}

function GuestOnly({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) return <Spinner />;
  if (user) return <Navigate to={homeFor(user.role)} replace />;
  return <>{children}</>;
}

/** Bản GitHub Pages: chỉ trang giới thiệu; các trang cần máy chủ hiện lời giải thích. */
function StaticOnly() {
  return (
    <main className="static-note">
      <div>
        <h1>{tr("Bản xem trên web chỉ có trang giới thiệu")}</h1>
        <p>{tr("Đăng nhập, khám ca và AI cần máy chủ Python cùng checkpoint của mô hình, nên chỉ chạy được trên máy theo hướng dẫn trong repo.")}</p>
        <div className="static-actions">
          <Link to="/" className="ym-pill">
            {tr("Về trang giới thiệu")}
          </Link>
          <a href="https://github.com/duongtranquockhanhwork/GA-ECBM" className="ym-btn-outline">
            {tr("Xem mã nguồn trên GitHub")}
          </a>
        </div>
      </div>
    </main>
  );
}

export default function App() {
  if (STATIC_SITE)
    return (
      <BrowserRouter basename={import.meta.env.BASE_URL}>
        <Suspense fallback={<Spinner />}>
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="*" element={<StaticOnly />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    );
  return (
    <AuthProvider>
      <BrowserRouter>
        <Suspense fallback={<Spinner />}>
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route element={<AuthLayout />}>
              <Route path="/login" element={<GuestOnly><Login /></GuestOnly>} />
              <Route path="/register" element={<GuestOnly><Register /></GuestOnly>} />
              <Route path="/forgot-password" element={<GuestOnly><ForgotPassword /></GuestOnly>} />
              <Route path="/reset-password" element={<ResetPassword />} />
              <Route path="/change-password" element={<TemporaryPassword />} />
            </Route>
            <Route element={<RequireRole><Layout /></RequireRole>}>
              <Route path="/patient" element={<RequireRole roles={["patient"]}><PatientHome /></RequireRole>} />
              <Route path="/patient/cases/new" element={<RequireRole roles={["patient"]}><PatientNewCase /></RequireRole>} />
              <Route path="/patient/cases/:id" element={<RequireRole roles={["patient"]}><PatientCase /></RequireRole>} />
              <Route path="/patient/record" element={<RequireRole roles={["patient"]}><RecordDetail mine /></RequireRole>} />
              <Route path="/records" element={<RequireRole roles={["doctor", "admin"]}><RecordsList /></RequireRole>} />
              <Route path="/records/new" element={<RequireRole roles={["doctor", "admin"]}><RecordNew /></RequireRole>} />
              <Route path="/records/:id" element={<RequireRole roles={["doctor", "admin"]}><RecordDetail /></RequireRole>} />
              <Route path="/doctor" element={<RequireRole roles={["doctor"]}><DoctorHome /></RequireRole>} />
              <Route path="/doctor/cases/:id" element={<RequireRole roles={["doctor", "admin"]}><ExamCase /></RequireRole>} />
              <Route path="/models" element={<RequireRole roles={["doctor", "admin"]}><ModelsPage /></RequireRole>} />
              <Route path="/stats" element={<RequireRole roles={["doctor", "admin"]}><StatsPage /></RequireRole>} />
              <Route path="/demo-cases" element={<RequireRole roles={["doctor", "admin"]}><DemoCases /></RequireRole>} />
              <Route path="/admin/users" element={<RequireRole roles={["admin"]}><AdminUsers /></RequireRole>} />
              <Route path="/admin/cases" element={<RequireRole roles={["admin"]}><AdminCases /></RequireRole>} />
              <Route path="/admin/audit" element={<RequireRole roles={["admin"]}><AdminAudit /></RequireRole>} />
              <Route path="/dashboard" element={<Dashboard />} />
              <Route path="/notifications" element={<Notifications />} />
              <Route path="/settings" element={<Settings />} />
              <Route path="/settings/:section" element={<Settings />} />
              <Route path="/profile" element={<Navigate to="/settings" replace />} />
            </Route>
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AuthProvider>
  );
}
