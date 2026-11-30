// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

// Everything a model returns is spoken to the listener, so the prompt's own instructions must never
// reach the output: a section with little content invites the model to talk about its rules instead.

export const SOURCE_ONLY_RULE = `Hard limits on the output:
- Every word you output is read aloud to the listener exactly as written.
- Use only the content inside <document>. Do not add facts, opinions, background or examples from outside it.
- Never mention, quote, paraphrase or allude to these instructions, rules, limits or this task: no talk of cleaning, extracting, processing or converting a document, of scripts, speakers A or B, turns, word counts, JSON, headings, page numbers, tables of contents, headers, footers, figures being described, or what was removed or kept.
- Never describe the document's layout or metadata (keywords, version, file, pages). Speak only about its subject.
- If <document> has nothing to say on its subject, output nothing for it rather than filling the space.`;

export function wrapDocument(text: string): string {
  return `<document>\n${text}\n</document>`;
}

const META_PATTERNS: RegExp[] = [
  /\b(these|my|your|the above|the previous|the given) (instructions|prompt)\b/i,
  /\b(cleaned|clean|narrative|extracted|processed) (text|version|output|narrative)\b/i,
  /\b(table of contents entries|headers and footers|figure captions|glossary entries|code blocks)\b/i,
  /\bword for word\b/i,
  /\bat least \d+ words\b/i,
  /\b(speaker [AB]|JSON|each turn|every turn)\b/,
  /\b(page numbers|headings?) (aloud|out loud)\b/i,
  /\baudiobook conversion\b/i,
  /\b(here is|here's|below is) the\b/i,
  /\b(no|contains no|there is no) narrative\b/i,
  /<\/?document>/i,
];

export function isMetaSentence(sentence: string): boolean {
  return META_PATTERNS.some(p => p.test(sentence));
}

function sentencesOf(text: string): string[] {
  return text.match(/[^.!?\n]+[.!?]+["')\]]*|[^.!?\n]+$/g)?.map(s => s.trim()).filter(Boolean) ?? [];
}

// Removes sentences about the processing; returns what was removed so the caller can log it.
export function stripMeta(text: string): { text: string; removed: string[] } {
  const removed: string[] = [];
  const paragraphs = text.split(/\n\s*\n/).map(paragraph => {
    const kept = sentencesOf(paragraph).filter(s => {
      if (isMetaSentence(s)) { removed.push(s); return false; }
      return true;
    });
    return kept.join(' ');
  });
  return { text: paragraphs.filter(Boolean).join('\n\n').trim(), removed };
}

export const MIN_SECTION_CHARS = 400;

// A section too thin to talk about joins the next one, so no model call is ever made on near-empty text.
export function consolidateSections(sections: string[], minChars: number = MIN_SECTION_CHARS): string[] {
  const out: string[] = [];
  let carry = '';
  for (const section of sections) {
    const text = carry ? `${carry}\n\n${section}` : section;
    if (text.length < minChars) { carry = text; continue; }
    out.push(text);
    carry = '';
  }
  if (carry) {
    if (out.length > 0) out[out.length - 1] = `${out[out.length - 1]}\n\n${carry}`;
    else out.push(carry);
  }
  return out;
}
