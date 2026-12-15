import test from 'node:test';
import assert from 'node:assert/strict';

import {
  RecordingStore,
  computePeakAndRms,
  concatFloat32Chunks,
  encodeWav16Mono,
  trimLeadingTrailingSilence,
} from '../audio-recorder.js';

const SR = 44100;

test('concatFloat32Chunks merges chunks and skips empties', () => {
  const a = new Float32Array([0.1, -0.2]);
  const b = new Float32Array(0);
  const c = new Float32Array([0.5, 0.75, -1.0]);
  const out = concatFloat32Chunks([a, b, c]);
  assert.equal(out.length, 5);
  assert.ok(Math.abs(out[0] - 0.1) < 1e-6);
  assert.ok(Math.abs(out[1] - (-0.2)) < 1e-6);
  assert.ok(Math.abs(out[2] - 0.5) < 1e-6);
  assert.ok(Math.abs(out[4] - (-1.0)) < 1e-6);
  assert.equal(concatFloat32Chunks([]).length, 0);
});

test('computePeakAndRms removes DC offset from RMS while preserving peak', () => {
  const dcOnly = new Float32Array(1024).fill(0.25);
  const dcStats = computePeakAndRms(dcOnly);
  assert.ok(dcStats.rms < 1e-6);
  assert.ok(Math.abs(dcStats.peak - 0.25) < 1e-6);

  const tone = new Float32Array(4096);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin((2 * Math.PI * 220 * i) / SR);
  }
  const toneStats = computePeakAndRms(tone);
  assert.ok(Math.abs(toneStats.rms - 0.5 / Math.SQRT2) < 0.01);
  assert.ok(toneStats.peak <= 0.501 && toneStats.peak >= 0.495);
});

test('trimLeadingTrailingSilence trims dead air and flags silent takes', () => {
  const silent = new Float32Array(SR);
  assert.equal(trimLeadingTrailingSilence(silent, SR).isSilent, true);

  const dcBiasedSilence = new Float32Array(SR).fill(0.15);
  assert.equal(trimLeadingTrailingSilence(dcBiasedSilence, SR).isSilent, true);

  // 1.0s silence + 0.4s 440Hz tone + 1.0s silence
  const total = new Float32Array(Math.round(SR * 2.4));
  const toneStart = SR;
  const toneEnd = Math.round(SR * 1.4);
  for (let i = toneStart; i < toneEnd; i++) {
    total[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / SR);
  }

  const trimmed = trimLeadingTrailingSilence(total, SR);
  assert.equal(trimmed.isSilent, false);
  assert.ok(trimmed.trimmedStartSec > 0.85 && trimmed.trimmedStartSec <= 0.95);
  assert.ok(trimmed.durationSec > 0.55 && trimmed.durationSec < 0.85);
});

test('encodeWav16Mono writes valid 44-byte RIFF WAVE PCM16 header and clamped samples', () => {
  const samples = new Float32Array([0, 1.0, -1.0, 1.5, -1.5, 0.5]);
  const wav = encodeWav16Mono(samples, 48000);
  assert.equal(wav.byteLength, 44 + samples.length * 2);

  const view = new DataView(wav.buffer);
  const ascii = (start, len) => String.fromCharCode(...wav.slice(start, start + len));
  assert.equal(ascii(0, 4), 'RIFF');
  assert.equal(view.getUint32(4, true), 36 + samples.length * 2);
  assert.equal(ascii(8, 4), 'WAVE');
  assert.equal(ascii(12, 4), 'fmt ');
  assert.equal(view.getUint32(16, true), 16);
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 48000);
  assert.equal(view.getUint32(28, true), 96000);
  assert.equal(view.getUint16(32, true), 2);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(ascii(36, 4), 'data');
  assert.equal(view.getUint32(40, true), samples.length * 2);

  assert.equal(view.getInt16(44, true), 0);
  assert.equal(view.getInt16(46, true), 32767);
  assert.equal(view.getInt16(48, true), -32768);
  assert.equal(view.getInt16(50, true), 32767);
  assert.equal(view.getInt16(52, true), -32768);
  assert.ok(Math.abs(view.getInt16(54, true) - 16384) <= 1);
});

test('RecordingStore saves, lists, trims to maxItems, deletes, and handles quota fallback', () => {
  const mem = new Map();
  const store = new RecordingStore(mem, 2);

  const makePayload = (n) => ({
    project: `Take ${n}`,
    sequence: [{ step: 0, label: 'E4', time_sec: 0, duration_sec: 0.5, positions: [] }],
    musicxml: '<score-partwise/>',
    modes_slices: { full: [] },
  });

  const e1 = store.save({ title: 'Riff 1', durationSec: 4.2, payload: makePayload(1) });
  const e2 = store.save({ title: 'Riff 2', durationSec: 5.5, payload: makePayload(2) });
  const e3 = store.save({ title: 'Riff 3', durationSec: 3.1, payload: makePayload(3) });

  const list = store.list();
  assert.equal(list.length, 2);
  assert.equal(list[0].id, e3.id);
  assert.equal(list[1].id, e2.id);

  store.remove(e2.id);
  assert.equal(store.list().length, 1);
  assert.equal(store.list()[0].id, e3.id);
  assert.ok(e1.id);

  // Simulate QuotaExceededError when musicxml is included
  let attempts = 0;
  const quotaStorage = {
    data: new Map(),
    getItem(k) { return this.data.get(k) ?? null; },
    setItem(k, v) {
      attempts++;
      if (v.includes('musicxml')) {
        throw new Error('QuotaExceededError');
      }
      this.data.set(k, v);
    },
  };
  const qStore = new RecordingStore(quotaStorage, 4);
  qStore.save({ title: 'Compactable', durationSec: 2.0, payload: makePayload(9) });
  assert.equal(attempts, 2);
  const saved = qStore.list();
  assert.equal(saved.length, 1);
  assert.equal(saved[0].title, 'Compactable');
  assert.equal(saved[0].payload.musicxml, undefined);
});
