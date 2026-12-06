"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";

export function useApi(path) {
  const [state, set] = useState({ loading: true });
  useEffect(() => {
    let on = true;
    set({ loading: true });
    api(path).then((data) => on && set({ data })).catch((e) => on && set({ error: e.message }));
    return () => { on = false; };
  }, [path]);
  return state;
}
