// Copyright (c) 2026 Mark Vriesenga
// SPDX-License-Identifier: MIT
// Licensed under the MIT License. See the LICENSE file in the project root.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { consolidateSections, stripMeta } from './guardrails';

test('stripMeta removes sentences about the processing and keeps document content', () => {
  const input = 'Here is the cleaned text. SysML v2 has a textual form. Every turn has at least 20 words, as the instructions say.\n\nThe API lets tools exchange models. Do not read headings aloud.';
  const { text, removed } = stripMeta(input);
  assert.equal(text, 'SysML v2 has a textual form.\n\nThe API lets tools exchange models.');
  assert.equal(removed.length, 3);
});

test('stripMeta keeps a style guide that talks about its own naming rules', () => {
  const input = 'These rules keep names consistent across the model. Follow the guidelines in chapter two.';
  assert.equal(stripMeta(input).text, input);
});

test('consolidateSections folds thin sections into the next one', () => {
  const big = 'x'.repeat(500);
  assert.deepEqual(consolidateSections(['Title', 'Contents', big, 'tail']), [`Title\n\nContents\n\n${big}\n\ntail`]);
  assert.deepEqual(consolidateSections([big, big]), [big, big]);
});
