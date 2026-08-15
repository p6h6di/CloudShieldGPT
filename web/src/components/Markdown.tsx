import Link from "next/link";
import type { ReactNode } from "react";

/**
 * A deliberately small Markdown renderer for assistant replies.
 *
 * The model is asked for short paragraphs and tight bullets, so the whole
 * grammar it can emit is headings, bullets, numbered items, bold, inline code
 * and fenced code. Pulling in a full parser (and a sanitiser to go with it)
 * would be more surface than that is worth.
 *
 * Identifiers are linkified: incident IDs become links into the report view and
 * ATT&CK technique IDs are highlighted, so a cited claim is one click from the
 * evidence behind it.
 */
export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  const lines = text.split("\n");
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        body.push(lines[i]);
        i += 1;
      }
      i += 1;
      blocks.push(
        <pre
          key={key++}
          className="num overflow-x-auto rounded-lg border border-line bg-[#070d18] p-3 text-[12.5px] text-dim"
        >
          {body.join("\n")}
        </pre>,
      );
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      blocks.push(
        <h3 key={key++} className="text-[14px] font-semibold text-text">
          <Inline text={heading[2]} />
        </h3>,
      );
      i += 1;
      continue;
    }

    if (/^\s*([-*•]|\d+[.)])\s+/.test(line)) {
      const items: { marker: string; text: string }[] = [];
      while (i < lines.length && /^\s*([-*•]|\d+[.)])\s+/.test(lines[i])) {
        const m = /^\s*([-*•]|\d+[.)])\s+(.*)$/.exec(lines[i])!;
        items.push({ marker: m[1], text: m[2] });
        i += 1;
        // fold continuation lines into the item they belong to
        while (i < lines.length && lines[i].trim() && !/^\s*([-*•]|\d+[.)])\s+/.test(lines[i])) {
          items[items.length - 1].text += ` ${lines[i].trim()}`;
          i += 1;
        }
      }
      blocks.push(
        <ul key={key++} className="space-y-1.5">
          {items.map((it, n) => (
            <li key={n} className="flex gap-2">
              <span className="num mt-px shrink-0 text-[12px] text-accent">
                {/^\d/.test(it.marker) ? it.marker : "›"}
              </span>
              <span className="min-w-0">
                <Inline text={it.text} />
              </span>
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    const para: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\s*([-*•]|\d+[.)])\s+/.test(lines[i]) &&
      !lines[i].trim().startsWith("```") &&
      !/^#{1,4}\s+/.test(lines[i])
    ) {
      para.push(lines[i].trim());
      i += 1;
    }
    blocks.push(
      <p key={key++}>
        <Inline text={para.join(" ")} />
      </p>,
    );
  }

  return <div className="space-y-2.5 text-[14px] leading-relaxed">{blocks}</div>;
}

const TOKEN = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|\bCS-\d{3,}\b|\bT\d{4}(?:\.\d{3})?\b)/g;

function Inline({ text }: { text: string }) {
  const out: ReactNode[] = [];
  let last = 0;
  let key = 0;
  for (const m of text.matchAll(TOKEN)) {
    const at = m.index ?? 0;
    if (at > last) out.push(text.slice(last, at));
    const tok = m[0];
    last = at + tok.length;

    if (tok.startsWith("**")) {
      // recurse: an incident ID inside bold should still be a link
      out.push(
        <strong key={key++} className="font-semibold text-text">
          <Inline text={tok.slice(2, -2)} />
        </strong>,
      );
    } else if (tok.startsWith("`")) {
      const inner = tok.slice(1, -1);
      const route = /^\/incidents\/(CS-\d{3,})$/.exec(inner);
      const code = (
        <code className="num rounded bg-[#131d33] px-1 py-px text-[12.5px] text-accent">
          {inner}
        </code>
      );
      out.push(
        route ? (
          <Link key={key++} href={`/incidents/${route[1]}`}>
            {code}
          </Link>
        ) : (
          <span key={key++}>{code}</span>
        ),
      );
    } else if (tok.startsWith("*")) {
      out.push(
        <em key={key++} className="text-text">
          <Inline text={tok.slice(1, -1)} />
        </em>,
      );
    } else if (tok.startsWith("CS-")) {
      out.push(
        <Link
          key={key++}
          href={`/incidents/${tok}`}
          className="num text-accent underline decoration-accent/35 underline-offset-2 hover:decoration-accent"
        >
          {tok}
        </Link>,
      );
    } else {
      out.push(
        <span key={key++} className="num text-violet">
          {tok}
        </span>,
      );
    }
  }
  if (last < text.length) out.push(text.slice(last));
  return <>{out}</>;
}
