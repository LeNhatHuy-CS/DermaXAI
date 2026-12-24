// Nút xuất danh sách ca ra Excel (bác sĩ: ca của mình, quản trị: mọi ca).
import { useState } from "react";
import { download } from "../api/client";
import { getLang, t as tr } from "../lib/i18n";
import { Button, Icon } from "./ui";

export default function ExportCases({ onError }: { onError: (msg: string) => void }) {
  const [busy, setBusy] = useState(false);
  return (
    <Button
      busy={busy}
      onClick={async () => {
        setBusy(true);
        try {
          await download("/export/cases", { lang: getLang() });
        } catch (e) {
          onError((e as Error).message);
        } finally {
          setBusy(false);
        }
      }}
    >
      <Icon name="sheet" /> {tr("Xuất Excel")}
    </Button>
  );
}
