import { Chat } from "@/components/Chat";
import { PageTitle } from "@/components/ui";

export const metadata = { title: "Assistant · CloudShieldGPT++" };

export default function AssistantPage() {
  return (
    <>
      <PageTitle
        title="Security assistant"
        subtitle="A Gemini-backed analyst companion with read-only tools over the running pipeline. It answers from live status, the incident buffer, explainable reports, the DAEG, the technique knowledge base and the measured evaluation — and shows you which of those it read."
      />
      <Chat />
    </>
  );
}
