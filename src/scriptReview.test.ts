// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { acceptTrim, applyEdits, removeRepeatedSentences } from './scriptReview';

test('a sentence already spoken earlier is removed later in the track', () => {
  const blocks = [
    [{ speaker: 'A' as const, text: 'SysML v2 gives every model a standard textual notation and an API. Welcome.' }],
    [{ speaker: 'B' as const, text: 'As we said, SysML v2 gives every model a standard textual notation and an API. Tools can now exchange models directly.' }],
  ];
  const { blocks: out, removed } = removeRepeatedSentences(blocks);
  assert.equal(removed, 1);
  assert.equal(out[1][0].text, 'Tools can now exchange models directly.');
});

test('a trim may only cut sentences, never reword them', () => {
  const original = 'First point. Second point. Third point.';
  assert.equal(acceptTrim(original, 'First point. Third point.'), 'First point. Third point.');
  assert.equal(acceptTrim(original, 'First point, reworded. Third point.'), null);
  assert.equal(acceptTrim(original, original), null);
});

test('review edits delete and trim turns by id', () => {
  const blocks = [[{ speaker: 'A' as const, text: 'Intro. Preview of everything.' }, { speaker: 'B' as const, text: 'Keep me.' }], [{ speaker: 'A' as const, text: 'Repeat.' }]];
  const out = applyEdits(blocks, { delete: ['1.0'], trim: [{ id: '0.0', text: 'Intro.' }] });
  assert.deepEqual(out.blocks, [[{ speaker: 'A', text: 'Intro.' }, { speaker: 'B', text: 'Keep me.' }], []]);
  assert.equal(out.dropped, 1);
  assert.equal(out.trimmed, 1);
});
