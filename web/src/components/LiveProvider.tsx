"use client";

import { createContext, useContext } from "react";
import { useLive, type Live } from "@/lib/useLive";

const LiveContext = createContext<Live | null>(null);

/** One socket per browser tab, shared by the shell chrome and every page. */
export function LiveProvider({ children }: { children: React.ReactNode }) {
  const live = useLive();
  return <LiveContext.Provider value={live}>{children}</LiveContext.Provider>;
}

export function useLiveContext(): Live {
  const ctx = useContext(LiveContext);
  if (!ctx) throw new Error("useLiveContext must be used inside <LiveProvider>");
  return ctx;
}
