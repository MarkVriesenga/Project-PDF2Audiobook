// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

// Each section is scripted on its own, so the finished talk track repeats itself: the opening previews
// what the sections then say in full, and sections restate each other. This pass reads the whole
// track once and removes the repeats, so it runs start to finish without saying anything twice.

import { SOURCE_ONLY_RULE } from './guardrails';

export interface ReviewTurn {
  speaker: 'A' | 'B';
  text: string;
}

export interface ReviewReport {
  duplicateSentences: number;
  droppedTurns: number;
  trimmedTurns: number;
}

const STOP = new Set('a an the and or but of to in on for with is are was were be it this that as by at from so we you they he she i its'.split(' '));

function contentWords(sentence: string): Set<string> {
  return new Set(sentence.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(w => w.length > 1 && !STOP.has(w)));
}

function overlap(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let shared = 0;
  for (const w of a) if (b.has(w)) shared++;
  return shared / Math.min(a.size, b.size);
}

export function sentencesOf(text: string): string[] {
  return text.match(/[^.!?]+[.!?]+["')\]]*|[^.!?]+$/g)?.map(s => s.trim()).filter(Boolean) ?? [];
}

const DUPLICATE_OVERLAP = 0.85;
const MIN_DUPLICATE_WORDS = 6;

// Drops any sentence whose content words are almost all in a sentence already spoken earlier.
export function removeRepeatedSentences(blocks: ReviewTurn[][]): { blocks: ReviewTurn[][]; removed: number } {
  const spoken: Set<string>[] = [];
  let removed = 0;
  const out = blocks.map(turns => turns.map(turn => {
    const kept = sentencesOf(turn.text).filter(sentence => {
      const words = contentWords(sentence);
      if (words.size >= MIN_DUPLICATE_WORDS && spoken.some(prior => overlap(words, prior) >= DUPLICATE_OVERLAP)) {
        removed++;
        return false;
      }
      spoken.push(words);
      return true;
    });
    return { ...turn, text: kept.join(' ') };
  }).filter(turn => turn.text));
  return { blocks: out, removed };
}

const REVIEW_CHARS = 150000;

const REVIEW_PROMPT = (script: string) => `You are editing the talk track of a two-person conversation about a document. Each line is one turn, labelled with its id.

Make it one clean conversation from beginning to end, with nothing said twice:
- The opening only says what the document is and who it is for. Delete any turn or sentence in the opening that previews or summarizes content the later turns cover.
- Delete any turn that repeats a point already made earlier, and remove repeated sentences from turns that also add something new.
- Delete recaps in the middle of the conversation and any turn that only restates what was just said.
- Keep every point that is made only once. Do not reorder turns.
- You may only delete whole turns or delete sentences from a turn. Never add, reword or merge words: every sentence you keep must appear exactly as written in the original turn.

${SOURCE_ONLY_RULE}

TALK TRACK:
${script}

Return ONLY a JSON object with no other output:
{"delete": ["<id>", ...], "trim": [{"id": "<id>", "text": "<the turn with only the kept sentences>"}]}`;

interface ReviewEdits {
  delete: string[];
  trim: { id: string; text: string }[];
}

function parseEdits(raw: string): ReviewEdits {
  const start = raw.indexOf('{');
  const end = raw.lastIndexOf('}');
  if (start < 0 || end < 0) throw new Error('Script review did not return a JSON object');
  const parsed = JSON.parse(raw.slice(start, end + 1)) as Partial<ReviewEdits>;
  return {
    delete: Array.isArray(parsed.delete) ? parsed.delete.map(String) : [],
    trim: Array.isArray(parsed.trim) ? parsed.trim.filter(t => t && typeof t.id === 'string' && typeof t.text === 'string') : [],
  };
}

// A trim is accepted only when every sentence it keeps is in the original turn, so the review can cut
// but can never introduce wording of its own.
export function acceptTrim(original: string, trimmed: string): string | null {
  const allowed = new Set(sentencesOf(original).map(s => s.replace(/\s+/g, ' ')));
  const kept = sentencesOf(trimmed).map(s => s.replace(/\s+/g, ' '));
  if (kept.length === 0 || kept.length >= allowed.size) return null;
  return kept.every(s => allowed.has(s)) ? kept.join(' ') : null;
}

export function applyEdits(blocks: ReviewTurn[][], edits: ReviewEdits): { blocks: ReviewTurn[][]; dropped: number; trimmed: number } {
  const deleteIds = new Set(edits.delete);
  const trims = new Map(edits.trim.map(t => [t.id, t.text]));
  let dropped = 0;
  let trimmed = 0;
  const out = blocks.map((turns, b) => turns.flatMap((turn, t) => {
    const id = `${b}.${t}`;
    if (deleteIds.has(id)) { dropped++; return []; }
    const trim = trims.get(id);
    const accepted = trim === undefined ? null : acceptTrim(turn.text, trim);
    if (accepted) { trimmed++; return [{ ...turn, text: accepted }]; }
    return [turn];
  }));
  return { blocks: out, dropped, trimmed };
}

function windowsOf(blocks: ReviewTurn[][]): number[][] {
  const windows: number[][] = [];
  let current: number[] = [];
  let size = 0;
  blocks.forEach((turns, b) => {
    const length = turns.reduce((n, t) => n + t.text.length + 8, 0);
    if (current.length > 0 && size + length > REVIEW_CHARS) { windows.push(current); current = []; size = 0; }
    current.push(b);
    size += length;
  });
  if (current.length > 0) windows.push(current);
  return windows;
}

export async function reviewScript(
  blocks: ReviewTurn[][],
  ask: (prompt: string) => Promise<string>,
): Promise<{ blocks: ReviewTurn[][]; report: ReviewReport }> {
  const deduped = removeRepeatedSentences(blocks);
  let current = deduped.blocks;
  let droppedTurns = 0;
  let trimmedTurns = 0;
  for (const window of windowsOf(current)) {
    const script = window
      .flatMap(b => current[b].map((turn, t) => `[${b}.${t}] ${turn.speaker}: ${turn.text}`))
      .join('\n');
    const result = applyEdits(current, parseEdits(await ask(REVIEW_PROMPT(script))));
    // The opening block must keep at least one turn, or the conversation starts mid-thought.
    if (result.blocks[0].length === 0 && current[0].length > 0) result.blocks[0] = [current[0][0]];
    current = result.blocks;
    droppedTurns += result.dropped;
    trimmedTurns += result.trimmed;
  }
  return { blocks: current, report: { duplicateSentences: deduped.removed, droppedTurns, trimmedTurns } };
}

// Summary mode is plain paragraphs, one voice: repeated sentences are removed the same way.
export function removeRepeatedParagraphSentences(paragraphGroups: string[][]): { groups: string[][]; removed: number } {
  const asTurns = paragraphGroups.map(group => group.map(text => ({ speaker: 'A' as const, text })));
  const { blocks, removed } = removeRepeatedSentences(asTurns);
  return { groups: blocks.map(turns => turns.map(t => t.text)), removed };
}
