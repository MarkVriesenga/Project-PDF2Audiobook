// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

import { SOURCE_ONLY_RULE, stripMeta, wrapDocument } from './guardrails';
import * as fs from 'fs';
import { complete } from './llm';

export interface CleaningResult {
  narrativeText: string;
  summaries: { type: string; content: string }[];
  removed: {
    headers: number;
    footers: number;
    toc: number;
    references: number;
    glossary: number;
    code: number;
    tables: number;
    figures: number;
  };
}

const MAX_SECTION_CHARS = 12000;

export function splitIntoSections(fullText: string): string[] {
  const headingRe = /^\d{1,2} [A-Z][^\n]{2,80}$/gm;
  const starts: number[] = [];
  let m: RegExpExecArray | null;
  while ((m = headingRe.exec(fullText)) !== null) {
    if (m[0].includes('....')) continue;
    starts.push(m.index);
  }

  const raw: string[] = [];
  const bounds = [0, ...starts.filter(s => s > 0), fullText.length];
  for (let i = 0; i < bounds.length - 1; i++) {
    const piece = fullText.slice(bounds[i], bounds[i + 1]).trim();
    if (piece) raw.push(piece);
  }

  const sections: string[] = [];
  for (const piece of raw) {
    if (piece.length <= MAX_SECTION_CHARS) {
      sections.push(piece);
      continue;
    }
    let current = '';
    for (const para of piece.split(/\n\s*\n/)) {
      const sentences = para.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [para];
      for (const s of sentences) {
        if ((current + s).length > MAX_SECTION_CHARS && current.trim()) {
          sections.push(current.trim());
          current = '';
        }
        current += s;
      }
      current += '\n\n';
    }
    if (current.trim()) sections.push(current.trim());
  }
  return sections;
}

// Paper metadata, never narrative: a "Keywords." / "Index Terms—" paragraph runs until the next blank line.
const KEYWORDS_BLOCK = /^[ \t]*(key ?words|index terms|key terms)\b[^\n]*(\n(?![ \t]*\n)[^\n]*)*/gim;

export function stripKeywords(text: string): string {
  return text.replace(KEYWORDS_BLOCK, '').replace(/\n{3,}/g, '\n\n');
}

export async function cleanWithLLM(rawText: string): Promise<CleaningResult> {
  const fullText = stripKeywords(rawText);
  const prompt = `Extract clean narrative text from this document for audiobook conversion.

${wrapDocument(fullText)}

Keep every sentence of the narrative word for word. Do not summarize, shorten, paraphrase or reorder anything. Remove only:
- Table of contents entries
- Headers and footers
- References section
- Glossary entries
- Keyword, key term and index term lists
- Code blocks
- Figure captions and table data (replace each with one short sentence describing it)

Output ONLY the cleaned text, nothing else. If the text contains no narrative at all, output nothing.

${SOURCE_ONLY_RULE}`;

  try {
    const narrative = stripMeta(await complete(prompt, 16000, true)).text;

    return {
      narrativeText: narrative,
      summaries: [],
      removed: {
        toc: fullText.includes('Table of Contents') ? 1 : 0,
        references: fullText.includes('References') ? 1 : 0,
        glossary: fullText.includes('Glossary') ? 1 : 0,
        headers: 0,
        footers: 0,
        code: 0,
        tables: 0,
        figures: 0,
      },
    };
  } catch (error) {
    throw new Error(`Cleaning failed: ${error instanceof Error ? error.message : String(error)}`);
  }
}
