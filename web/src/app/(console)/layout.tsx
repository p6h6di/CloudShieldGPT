import { Shell } from "@/components/Shell";

/** Everything under this group renders inside the console chrome. */
export default function ConsoleLayout({ children }: LayoutProps<"/">) {
  return <Shell>{children}</Shell>;
}
