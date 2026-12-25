// Khung chung của đăng nhập / đăng ký / quên mật khẩu: cùng đầu trang, dải xanh và thẻ trắng như trang giới thiệu,
// theo cả giao diện sáng và tối. Khi chuyển giữa các trang này khung đứng yên, chỉ nội dung trong thẻ đổi.
import { Outlet, useLocation } from "react-router-dom";
import { t as tr } from "../lib/i18n";
import { Brand, Disclaimer } from "./Layout";
import { HeroArcs, PrefToggles } from "./ui";

export default function AuthLayout() {
  const { pathname } = useLocation();
  const wide = pathname.startsWith("/register");
  return (
    <div className="auth-page">
      <header className="ym-header">
        <div className="lp-container ym-header-inner">
          <Brand size={32} />
          <div className="ym-header-actions">
            <PrefToggles />
          </div>
        </div>
      </header>
      <Disclaimer />
      <main className={`ym-hero auth-hero ${wide ? "is-wide" : ""}`}>
        <HeroArcs />
        <div className="lp-container auth-grid">
          <div className="ym-hero-text auth-intro">
            <h2>{tr("Hỗ trợ bác sĩ đọc ảnh soi da")}</h2>
            <p>{tr("GA-ECBM phân loại ảnh soi da thành 5 lớp và dự đoán 7 tiêu chí của thang 7 điểm; bác sĩ xác nhận hoặc sửa từng tiêu chí, chẩn đoán cập nhật ngay.")}</p>
          </div>
          <div className="auth-panel">
            <div className="auth-fade" key={pathname}>
              <Outlet />
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
