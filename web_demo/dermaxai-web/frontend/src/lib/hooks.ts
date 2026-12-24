import { useCallback, useEffect, useRef, useState } from "react";
import { api, imageUrl } from "../api/client";

/** Tải dữ liệu từ API: trả {data, error, loading, reload}. deps đổi thì tải lại. */
export function useApi<T>(path: string | null, query?: Record<string, unknown>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(!!path);
  const key = JSON.stringify(query ?? {});
  const seq = useRef(0);

  const reload = useCallback(async () => {
    if (!path) return;
    const mine = ++seq.current;
    setLoading(true);
    setError(null);
    try {
      const result = await api<T>(path, { query });
      if (mine === seq.current) setData(result);
    } catch (e) {
      if (mine === seq.current) setError((e as Error).message);
    } finally {
      if (mine === seq.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, key, ...deps]);

  useEffect(() => {
    reload();
  }, [reload]);

  return { data, error, loading, reload, setData };
}

/** Ảnh cần JWT: trả object URL hoặc null khi đang tải / lỗi. */
export function useImage(path: string | null) {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let alive = true;
    setSrc(null);
    setFailed(false);
    if (path)
      imageUrl(path)
        .then((u) => alive && setSrc(u))
        .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, [path]);
  return { src, failed };
}
