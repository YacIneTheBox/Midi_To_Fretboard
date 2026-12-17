import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildCoachingHint,
  computeRms,
  detectMonophonicPitch,
  detectTargetNoteOverRing,
  estimatePolyphonicPitches,
  midiToFreq,
  scoreChordMatch,
} from '../pitch-detector.js';
import {
  PracticeEngine,
  ScoreStore,
  computeStars,
} from '../practice-engine.js';

const SR = 44100;

function synthGuitarTone(midis, {
  durationSec = 0.25,
  amplitude = 0.35,
  perNoteAmps = null,
  dcOffset = 0,
  detuneCents = 0,
  attenuateBassFundamental = false,
  harmonics = [1.0, 0.7, 0.48, 0.3, 0.16],
} = {}) {
  const n = Math.floor(SR * durationSec);
  const out = new Float32Array(n);
  const defaultAmp = amplitude / Math.sqrt(Math.max(1, midis.length));

  midis.forEach((midi, idx) => {
    const perNoteAmp = perNoteAmps ? perNoteAmps[idx] : defaultAmp;
    const f0 = midiToFreq(midi) * Math.pow(2, detuneCents / 1200);
    for (let h = 1; h <= harmonics.length; h++) {
      let weight = harmonics[h - 1];
      if (attenuateBassFundamental && h === 1 && midi <= 52) {
        weight *= 0.15;
      }
      const freq = f0 * h;
      if (freq > SR * 0.45) continue;
      for (let i = 0; i < n; i++) {
        out[i] += perNoteAmp * weight * Math.sin((2 * Math.PI * freq * i) / SR);
      }
    }
  });
  if (dcOffset !== 0) {
    for (let i = 0; i < n; i++) out[i] += dcOffset;
  }
  return out;
}

function makeSteps(specs) {
  return specs.map((spec, idx) => ({
    step: idx,
    label: spec.label || `Step ${idx + 1}`,
    time_sec: spec.time_sec ?? idx * 0.8,
    duration_sec: spec.duration_sec ?? 0.6,
    positions: spec.midis.map((midi, j) => ({
      python_string: 5 - j,
      guitar_string: j + 1,
      fret: Math.max(0, midi - 40),
      finger: j === 0 ? 1 : Math.min(4, j + 1),
      midi,
      pitch: `M${midi}`,
    })),
  }));
}

test('detectMonophonicPitch accurately detects guitar notes across all 6 strings and high frets', () => {
  const testMidis = [40, 45, 50, 55, 59, 64, 69, 76, 81];
  for (const midi of testMidis) {
    const buf = synthGuitarTone([midi]);
    const res = detectMonophonicPitch(buf, SR);
    assert.ok(res, `Expected pitch detection for MIDI ${midi}`);
    assert.equal(res.midi, midi, `Expected MIDI ${midi}, got ${res.midi}`);
    assert.ok(Math.abs(res.cents) <= 10, `Expected <= 10 cents error, got ${res.cents}`);
    assert.ok(res.clarity > 0.85);
  }
});

test('detectMonophonicPitch rejects silence and deterministic pseudo-noise', () => {
  const silent = new Float32Array(4096);
  assert.equal(detectMonophonicPitch(silent, SR), null);

  // Deterministic LCG white noise (no random flakiness)
  const noise = new Float32Array(4096);
  let seed = 1337;
  for (let i = 0; i < noise.length; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    noise[i] = ((seed / 0xffffffff) * 2 - 1) * 0.25;
  }
  assert.equal(detectMonophonicPitch(noise, SR), null);

  // Constant DC bias alone must read ~0 RMS and return null
  const dcOnly = new Float32Array(4096).fill(0.15);
  assert.ok(computeRms(dcOnly) < 1e-6);
  assert.equal(detectMonophonicPitch(dcOnly, SR), null);
});

test('detectMonophonicPitch handles quiet acoustic pluck and hardware DC offset', () => {
  const quiet = synthGuitarTone([64], { amplitude: 0.008 });
  assert.ok(computeRms(quiet) > 0.004);
  const quietRes = detectMonophonicPitch(quiet, SR);
  assert.ok(quietRes, 'Expected quiet acoustic guitar signal to pass default rmsGate');
  assert.equal(quietRes.midi, 64);

  const dcBiased = synthGuitarTone([50], { amplitude: 0.12, dcOffset: 0.2 });
  const dcRes = detectMonophonicPitch(dcBiased, SR);
  assert.ok(dcRes, 'Expected YIN to ignore +0.2 DC offset');
  assert.equal(dcRes.midi, 50);

  // Overlapping A3 (57) + D4 (62) share GCD period at D2 (38); spectral verification
  // must prevent locking onto phantom sub-harmonic D2 and return one of the true notes.
  const overlap = synthGuitarTone([57, 62], { perNoteAmps: [0.16, 0.28] });
  const overlapRes = detectMonophonicPitch(overlap, SR);
  assert.ok(overlapRes, 'Expected overlapping A3+D4 to return a true pitch');
  assert.notEqual(overlapRes.midi, 38, 'Must not lock onto phantom GCD sub-harmonic D2');
  assert.ok([57, 62].includes(overlapRes.midi), `Expected 57 or 62, got ${overlapRes.midi}`);

  // Low E2 (40) with heavily attenuated fundamental (laptop mic roll-off) must still
  // detect MIDI 40 instead of bumping an octave to E3 (52) when 3*f0 is present.
  const rolledOffE2 = synthGuitarTone([40], { amplitude: 0.25, harmonics: [0.02, 0.7, 0.5, 0.35, 0.2] });
  const rolledOffRes = detectMonophonicPitch(rolledOffE2, SR);
  assert.ok(rolledOffRes, 'Expected rolled-off E2 to detect pitch');
  assert.equal(rolledOffRes.midi, 40);
});

test('buildCoachingHint gives actionable English coaching hints', () => {
  const target = [{ midi: 64, pitch: 'E4' }];
  assert.equal(buildCoachingHint({ midi: 64, cents: 4 }, target).status, 'hit');
  assert.match(buildCoachingHint({ midi: 64, cents: -36 }, target).text, /slightly flat/);
  assert.match(buildCoachingHint({ midi: 65, cents: 0 }, target).text, /1 fret too high/);
  assert.match(buildCoachingHint({ midi: 62, cents: 0 }, target).text, /2 frets too low/);
  assert.equal(buildCoachingHint({ midi: 45, cents: 0 }, target).status, 'wrong');
  assert.equal(
    buildCoachingHint({ midi: 76, cents: 0 }, target, { octaveLenient: true }).status,
    'hit',
  );
});

test('scoreChordMatch validates chords (including bass-attenuated) and rejects wrong chords', () => {
  const cMajor = [48, 52, 55, 60, 64];
  const aMinor = [45, 52, 57, 60, 64];
  const gMajor = [43, 47, 50, 55, 59, 67];
  const mario3Voice = [50, 66, 76];

  assert.equal(scoreChordMatch(synthGuitarTone(cMajor), SR, cMajor).matched, true);
  assert.equal(scoreChordMatch(synthGuitarTone(aMinor), SR, aMinor).matched, true);
  assert.equal(scoreChordMatch(synthGuitarTone(mario3Voice), SR, mario3Voice).matched, true);

  const laptopMicC = synthGuitarTone(cMajor, { attenuateBassFundamental: true });
  assert.equal(scoreChordMatch(laptopMicC, SR, cMajor).matched, true);

  const unbalancedC = synthGuitarTone(cMajor, { perNoteAmps: [0.5, 0.3, 0.2, 0.1, 0.08] });
  assert.equal(scoreChordMatch(unbalancedC, SR, cMajor).matched, true);

  const unbalancedMario = synthGuitarTone(mario3Voice, { perNoteAmps: [0.5, 0.12, 0.08] });
  assert.equal(scoreChordMatch(unbalancedMario, SR, mario3Voice).matched, true);

  const gAgainstC = scoreChordMatch(synthGuitarTone(gMajor), SR, cMajor);
  assert.equal(gAgainstC.matched, false);

  const amAgainstC = scoreChordMatch(synthGuitarTone(aMinor), SR, cMajor);
  assert.equal(amAgainstC.matched, false);

  const singleAgainstDyad = scoreChordMatch(synthGuitarTone([48]), SR, [48, 52]);
  assert.equal(singleAgainstDyad.matched, false);

  const singleAgainstOctave = scoreChordMatch(synthGuitarTone([48]), SR, [48, 60]);
  assert.equal(singleAgainstOctave.matched, false);

  assert.equal(scoreChordMatch(synthGuitarTone([48, 52]), SR, [48, 52]).matched, true);
  assert.equal(scoreChordMatch(synthGuitarTone([48, 60]), SR, [48, 60]).matched, true);

  // Pure sine C3 (no h2 peak -> i1 === -1 for C4) must safely reject [48, 60] without throwing
  const pureSineC3 = synthGuitarTone([48], { harmonics: [1.0] });
  assert.equal(scoreChordMatch(pureSineC3, SR, [48, 60]).matched, false);

  const polyMario = estimatePolyphonicPitches(synthGuitarTone(mario3Voice), SR);
  const extractedMidis = polyMario.notes.map((n) => n.midi);
  for (const m of mario3Voice) {
    assert.ok(extractedMidis.includes(m), `Expected polyphonic voice ${m} in ${extractedMidis}`);
  }

  const octaveSwap = scoreChordMatch(synthGuitarTone([60]), SR, [48], { octaveLenient: true });
  assert.equal(octaveSwap.matched, true);
});

test('PracticeEngine Wait Mode enforces 2-frame stability and repeated-note re-attack guard', () => {
  const steps = makeSteps([
    { label: 'M1', midis: [64] },
    { label: 'M2 (repeat)', midis: [64] },
    { label: 'M3', midis: [60] },
  ]);
  const engine = new PracticeEngine({ mode: 'wait', rmsGate: 0.012 });
  engine.setSequence(steps, 0);
  engine.start(0);

  const e4 = synthGuitarTone([64], { amplitude: 0.35 });
  const c4 = synthGuitarTone([60], { amplitude: 0.35 });
  const silence = new Float32Array(8192);

  // Frame 1: tracking, not yet advanced
  const r1 = engine.processAudioFrame(e4, SR, 100);
  assert.equal(r1.event, 'tracking');
  assert.equal(engine.currentStepIdx, 0);

  // Frame 2: advances to repeated step 1
  const r2 = engine.processAudioFrame(e4, SR, 130);
  assert.equal(r2.event, 'hit');
  assert.equal(engine.currentStepIdx, 1);
  assert.equal(engine.needsReattack, true);

  // Holding the same steady ringing note must NOT auto-skip repeated step 1
  assert.equal(engine.processAudioFrame(e4, SR, 200).event, 'settling');
  assert.equal(engine.processAudioFrame(e4, SR, 300).event, 'awaiting_reattack');
  assert.equal(engine.processAudioFrame(e4, SR, 400).event, 'awaiting_reattack');
  assert.equal(engine.currentStepIdx, 1);

  // Brief silence dip + re-pluck cleanly advances step 1 -> step 2
  engine.processAudioFrame(silence, SR, 450);
  assert.equal(engine.processAudioFrame(e4, SR, 520).event, 'tracking');
  const r3 = engine.processAudioFrame(e4, SR, 550);
  assert.equal(r3.event, 'hit');
  assert.equal(engine.currentStepIdx, 2);

  // Final distinct note after settle window finishes song
  assert.equal(engine.processAudioFrame(c4, SR, 700).event, 'tracking');
  const r4 = engine.processAudioFrame(c4, SR, 730);
  assert.equal(r4.event, 'hit');
  assert.equal(r4.finished, true);
  assert.equal(engine.isFinished, true);
  assert.equal(engine.getSummary().stars, 3);
});

test('PracticeEngine Arpeggio mode validates chord notes one by one', () => {
  const steps = makeSteps([{ label: 'Cmaj', midis: [48, 52, 55] }]);
  const engine = new PracticeEngine({ mode: 'wait', chordMode: 'arpeggio' });
  engine.setSequence(steps, 0);
  engine.start(0);

  const c3 = synthGuitarTone([48]);
  const e3 = synthGuitarTone([52]);
  const g3 = synthGuitarTone([55]);

  engine.processAudioFrame(c3, SR, 100);
  const p1 = engine.processAudioFrame(c3, SR, 130);
  assert.equal(p1.event, 'partial');
  assert.deepEqual(p1.matchedMidis, [48]);
  assert.equal(engine.isFinished, false);

  engine.processAudioFrame(e3, SR, 250);
  const p2 = engine.processAudioFrame(e3, SR, 280);
  assert.equal(p2.event, 'partial');
  assert.deepEqual(p2.matchedMidis.sort(), [48, 52]);

  engine.processAudioFrame(g3, SR, 400);
  const p3 = engine.processAudioFrame(g3, SR, 430);
  assert.equal(p3.event, 'hit');
  assert.equal(p3.finished, true);
});

test('PracticeEngine Virtual fretboard clicks support single notes, wrong hints, and multi-note chords', () => {
  const steps = makeSteps([
    { label: 'Single', midis: [64] },
    { label: 'Dyad', midis: [48, 52] },
  ]);
  const engine = new PracticeEngine({ mode: 'wait' });
  engine.setSequence(steps, 0);
  engine.start(0);

  const wrong = engine.processVirtualNote({ midi: 65 }, 10);
  assert.equal(wrong.event, 'wrong');
  assert.match(wrong.coaching.text, /1 fret too high/);
  assert.equal(engine.currentStepIdx, 0);

  const hit1 = engine.processVirtualNote({ midi: 64 }, 20);
  assert.equal(hit1.event, 'hit');
  assert.equal(engine.currentStepIdx, 1);

  const part = engine.processVirtualNote({ midi: 48 }, 30);
  assert.equal(part.event, 'partial');
  const hit2 = engine.processVirtualNote({ midi: 52 }, 40);
  assert.equal(hit2.event, 'hit');
  assert.equal(hit2.finished, true);
});

test('PracticeEngine Rhythm Hero timing windows (Parfait / Bien / Raté) & latency offset', () => {
  const steps = makeSteps([
    { label: 'N1', midis: [64], time_sec: 1.0 },
    { label: 'N2', midis: [60], time_sec: 2.0 },
    { label: 'N3', midis: [55], time_sec: 3.0 },
  ]);
  const engine = new PracticeEngine({ mode: 'rhythm', speed: 1.0, latencyOffsetMs: 0 });
  engine.setSequence(steps, 0);
  engine.start(0);

  // Count-in is 2.1s, starting songTimeSec = 1.0 (step 0 time)
  // At t=2100ms, songTimeSec = 1.0 (delta = 0ms -> Perfect)
  engine.tick(2100);
  assert.equal(engine.countInRemainingSec, 0);
  const h1 = engine.processAudioFrame(synthGuitarTone([64]), SR, 2120);
  engine.tick(2120);
  assert.equal(h1.event, 'hit');
  assert.equal(h1.judgment, 'perfect');

  // Step 1 is at 2.0s (reached at t=3100ms). Play at t=3290ms (+190ms -> Good)
  engine.tick(3290);
  const h2 = engine.processAudioFrame(synthGuitarTone([60]), SR, 3290);
  assert.equal(h2.event, 'hit');
  assert.equal(h2.judgment, 'good');

  // Step 2 is at 3.0s (reached at t=4100ms). Advance past 4370ms (-270ms -> Miss)
  const misses = engine.tick(4400);
  assert.equal(misses.length, 1);
  assert.equal(misses[0].event, 'miss');
  assert.equal(engine.isFinished, true);

  const summary = engine.getSummary();
  assert.equal(summary.perfects, 1);
  assert.equal(summary.goods, 1);
  assert.equal(summary.misses, 1);
  assert.equal(summary.streak, 0);
  assert.equal(summary.maxStreak, 2);

  // Verify latencyOffsetMs shifts the active hit window cleanly (+120ms offset -> +120ms late sounds "on time")
  const offsetEngine = new PracticeEngine({ mode: 'rhythm', speed: 1.0, latencyOffsetMs: 120 });
  offsetEngine.setSequence(makeSteps([{ label: 'N1', midis: [64], time_sec: 1.0 }]), 0);
  offsetEngine.start(0);
  offsetEngine.tick(2220); // 120ms past nominal 2100ms, compensated to 0ms -> Perfect
  const hOffset = offsetEngine.processAudioFrame(synthGuitarTone([64]), SR, 2220);
  assert.equal(hOffset.event, 'hit');
  assert.equal(hOffset.judgment, 'perfect');
});

test('PracticeEngine A-B loop, skipStep, and ScoreStore persistence', () => {
  const steps = makeSteps([
    { midis: [48] },
    { midis: [50] },
    { midis: [52] },
    { midis: [53] },
  ]);
  const engine = new PracticeEngine({ mode: 'wait' });
  engine.setSequence(steps, 0);
  engine.start(0);
  engine.setLoopRange(1, 2);
  assert.equal(engine.currentStepIdx, 1);

  const s1 = engine.skipStep(50);
  assert.equal(s1.event, 'skip');
  assert.equal(engine.currentStepIdx, 2);

  const h2 = engine.processVirtualNote(52, 100);
  assert.equal(h2.event, 'hit');
  assert.equal(h2.wrappedLoop, true);
  assert.equal(engine.currentStepIdx, 1);
  assert.equal(engine.loopPasses, 1);

  assert.equal(computeStars({ accuracy: 0.96, mode: 'wait', perfects: 0, attempted: 10 }), 3);
  assert.equal(computeStars({ accuracy: 0.96, mode: 'rhythm', perfects: 5, attempted: 10 }), 2);
  assert.equal(computeStars({ accuracy: 0.65, mode: 'wait', perfects: 0, attempted: 10 }), 1);
  assert.equal(computeStars({ accuracy: 0.40, mode: 'wait', perfects: 0, attempted: 10 }), 0);

  const mem = new Map();
  const store = new ScoreStore(mem);
  const meta = { title: 'Test Song', difficulty: 'hard', tuningKey: 'standard', capo: 0, numSteps: 4 };
  const first = store.saveAttempt(meta, { stars: 3, accuracy: 1.0, maxStreak: 4, mode: 'wait' });
  assert.equal(first.isNewBest, true);
  const lower = store.saveAttempt(meta, { stars: 1, accuracy: 0.65, maxStreak: 2, mode: 'wait' });
  assert.equal(lower.isNewBest, false);
  assert.equal(store.getBest(meta).stars, 3);
  assert.equal(store.getBest(meta).accuracy, 1.0);
});

test('High-note quiet attacks, over-ring rescue, harmonic-alias safety, rapid re-attack, and weak treble chords', () => {
  // 1. Quiet fast-decaying high notes (E5=76, A5=81, C6=84) in trailing 46ms of an 8192-sample buffer with room noise
  const roomNoise = () => {
    const out = new Float32Array(8192);
    let seed = 99;
    for (let i = 0; i < out.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      out[i] = ((seed / 0xffffffff) * 2 - 1) * 0.0022;
    }
    return out;
  };
  for (const midi of [76, 81, 84]) {
    const buf = roomNoise();
    const f0 = midiToFreq(midi);
    for (let i = 6144; i < 8192; i++) {
      const t = (i - 6144) / SR;
      buf[i] += 0.0085 * Math.exp(-t / 0.10) * (Math.sin(2 * Math.PI * f0 * t) + 0.3 * Math.sin(4 * Math.PI * f0 * t));
    }
    const engine = new PracticeEngine({ mode: 'wait' });
    engine.setSequence(makeSteps([{ label: `H${midi}`, midis: [midi] }]), 0);
    engine.start(0);
    const f1 = engine.processAudioFrame(buf, SR, 100);
    assert.equal(f1.event, 'tracking', `Expected frame 1 tracking for quiet MIDI ${midi}, got ${f1.event}`);
    const f2 = engine.processAudioFrame(buf, SR, 130);
    assert.equal(f2.event, 'hit', `Expected frame 2 hit for quiet MIDI ${midi}`);
  }

  // 2. Soft E5 (76) plucked over 2.5x louder ringing D3 (50) with harmonics -> validated cleanly over 3 frames / 45ms
  const overRing = new Float32Array(8192);
  const fD3 = midiToFreq(50);
  const fE5 = midiToFreq(76);
  for (let i = 0; i < 8192; i++) {
    const t = i / SR;
    overRing[i] += 0.08 * (Math.sin(2 * Math.PI * fD3 * t) + 0.7 * Math.sin(4 * Math.PI * fD3 * t) + 0.5 * Math.sin(6 * Math.PI * fD3 * t));
    if (i >= 6144) {
      const t2 = (i - 6144) / SR;
      overRing[i] += 0.032 * Math.exp(-t2 / 0.15) * (Math.sin(2 * Math.PI * fE5 * t2) + 0.3 * Math.sin(4 * Math.PI * fE5 * t2));
    }
  }
  const ringEngine = new PracticeEngine({ mode: 'wait' });
  ringEngine.setSequence(makeSteps([{ label: 'E5overD3', midis: [76] }]), 0);
  ringEngine.start(0);
  assert.equal(ringEngine.processAudioFrame(overRing, SR, 100).event, 'tracking');
  assert.equal(ringEngine.processAudioFrame(overRing, SR, 125).event, 'tracking');
  const ringHit = ringEngine.processAudioFrame(overRing, SR, 150);
  assert.equal(ringHit.event, 'hit');
  assert.equal(ringHit.finished, true);

  // 3. Negative harmonic-alias safety checks: rich E3 (52) & rolled-off E2 (40) must NOT trigger E4 (64) or B4 (71), nor E5 trigger F5
  const richE3 = synthGuitarTone([52], { amplitude: 0.25, harmonics: [1.0, 0.75, 0.55, 0.38, 0.22] });
  assert.equal(detectTargetNoteOverRing(richE3, SR, [64]), null, 'E3 2nd harmonic must not trigger E4');
  assert.equal(detectTargetNoteOverRing(richE3, SR, [71]), null, 'E3 3rd harmonic must not trigger B4');
  const rolledE2 = synthGuitarTone([40], { amplitude: 0.25, harmonics: [0.02, 0.7, 0.5, 0.35, 0.2] });
  assert.equal(detectTargetNoteOverRing(rolledE2, SR, [52]), null, 'Rolled-off E2 harmonic must not trigger E3');

  const wrongSemiEngine = new PracticeEngine({ mode: 'wait' });
  wrongSemiEngine.setSequence(makeSteps([{ label: 'F5', midis: [77] }]), 0);
  wrongSemiEngine.start(0);
  const e5Tone = synthGuitarTone([76]);
  assert.equal(wrongSemiEngine.processAudioFrame(e5Tone, SR, 100).event, 'mismatch');
  assert.equal(wrongSemiEngine.processAudioFrame(e5Tone, SR, 130).event, 'mismatch');

  // 4. Rapid repeated high notes (E5 -> E5, 170 ms apart in an 8192-sample stream) -> second pluck re-attacks cleanly
  const stream = new Float32Array(Math.floor(SR * 0.5));
  for (let i = 0; i < stream.length; i++) {
    const t = i / SR;
    if (t >= 0.05) stream[i] += 0.045 * Math.exp(-(t - 0.05) / 0.12) * Math.sin(2 * Math.PI * fE5 * (t - 0.05));
    if (t >= 0.22) stream[i] += 0.045 * Math.exp(-(t - 0.22) / 0.12) * Math.sin(2 * Math.PI * fE5 * (t - 0.22));
  }
  const repEngine = new PracticeEngine({ mode: 'wait' });
  repEngine.setSequence(makeSteps([{ label: 'E5-1', midis: [76] }, { label: 'E5-2', midis: [76] }]), 0);
  repEngine.start(0);
  let repFinished = false;
  for (let ms = 60; ms <= 450; ms += 16) {
    const end = Math.min(stream.length, Math.floor((ms / 1000) * SR));
    const frame = stream.subarray(Math.max(0, end - 8192), end);
    const res = repEngine.processAudioFrame(frame, SR, ms);
    if (res?.finished) {
      repFinished = true;
      break;
    }
  }
  assert.equal(repFinished, true, 'Expected rapid repeated E5 -> E5 to trigger re-attack and finish');

  // 5. Mario chord [50, 66, 76] with soft pure-ish high E5 vs loud bass D3
  const marioWeakTreble = new Float32Array(8192);
  const fF4s = midiToFreq(66);
  for (let i = 0; i < 8192; i++) {
    const t = i / SR;
    marioWeakTreble[i] += 0.30 * (Math.sin(2 * Math.PI * fD3 * t) + 0.7 * Math.sin(4 * Math.PI * fD3 * t) + 0.5 * Math.sin(6 * Math.PI * fD3 * t));
    marioWeakTreble[i] += 0.14 * (Math.sin(2 * Math.PI * fF4s * t) + 0.5 * Math.sin(4 * Math.PI * fF4s * t));
    marioWeakTreble[i] += 0.020 * (Math.sin(2 * Math.PI * fE5 * t) + 0.1 * Math.sin(4 * Math.PI * fE5 * t));
  }
  assert.equal(scoreChordMatch(marioWeakTreble, SR, [50, 66, 76]).matched, true);
  assert.equal(scoreChordMatch(marioWeakTreble, SR, [50, 67, 76]).matched, false);
});

test('PracticeEngine rejects broadband noise, pink room rumble, and guitar body-tap/scrape bursts', () => {
  const makeWhiteNoise = (amp, seedStart = 1234) => {
    const out = new Float32Array(8192);
    let seed = seedStart;
    for (let i = 0; i < out.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      out[i] = ((seed / 0xffffffff) * 2 - 1) * amp;
    }
    return out;
  };

  const makePinkRumble = (amp, seedStart = 5678) => {
    const white = makeWhiteNoise(1, seedStart);
    const out = new Float32Array(8192);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    for (let i = 0; i < out.length; i++) {
      b0 = 0.99 * b0 + white[i] * 0.08;
      b1 = 0.96 * b1 + white[i] * 0.14;
      b2 = 0.85 * b2 + white[i] * 0.20;
      out[i] = (b0 + b1 + b2) * amp;
    }
    return out;
  };

  const makeScrapeBurst = (amp, seedStart = 9012) => {
    const white = makeWhiteNoise(1, seedStart);
    const out = new Float32Array(8192);
    for (let i = 6144; i < 8192; i++) {
      const t = (i - 6144) / SR;
      out[i] = white[i] * amp * Math.exp(-t / 0.025);
    }
    return out;
  };

  const makeResonantScrape = (amp, centerHz, seedStart = 4321) => {
    const white = makeWhiteNoise(1, seedStart);
    const out = new Float32Array(8192);
    const r = 0.94;
    const c = 2 * r * Math.cos((2 * Math.PI * centerHz) / SR);
    const r2 = r * r;
    let y1 = 0;
    let y2 = 0;
    for (let i = 4096; i < 8192; i++) {
      const y = white[i] * 0.08 + c * y1 - r2 * y2;
      y2 = y1;
      y1 = y;
      out[i] = y * amp;
    }
    return out;
  };

  const noiseGenerators = [
    (frameIdx) => makeWhiteNoise(0.05, 100 + frameIdx * 7919),
    (frameIdx) => makeWhiteNoise(0.20, 200 + frameIdx * 7919),
    (frameIdx) => makePinkRumble(0.06, 300 + frameIdx * 7919),
    (frameIdx) => makeScrapeBurst(0.15, 400 + frameIdx * 7919),
    (frameIdx) => makeResonantScrape(0.20, 700, 500 + frameIdx * 7919),
    (frameIdx) => makeResonantScrape(0.20, midiToFreq(76), 600 + frameIdx * 7919),
  ];

  const targetCases = [
    { label: 'High E5', midis: [76] },
    { label: 'Mid G3', midis: [55] },
    { label: 'Cmaj chord', midis: [48, 52, 55] },
    { label: 'Mario chord', midis: [50, 66, 76] },
  ];

  for (const tc of targetCases) {
    for (let gIdx = 0; gIdx < noiseGenerators.length; gIdx++) {
      const engine = new PracticeEngine({ mode: 'wait' });
      engine.setSequence(makeSteps([{ label: tc.label, midis: tc.midis }, { label: 'Next', midis: [60] }]), 0);
      engine.start(0);
      for (let f = 0; f < 20; f++) {
        const buf = noiseGenerators[gIdx](f);
        engine.processAudioFrame(buf, SR, 100 + f * 16);
      }
      assert.equal(engine.stats.hits, 0, `Noise generator ${gIdx} must not advance ${tc.label}`);
      assert.equal(engine.currentStepIdx, 0, `Noise generator ${gIdx} moved step on ${tc.label}`);
    }
  }
});

test('PracticeEngine handles unmuted sustaining strings across melodies, arpeggios, chords, and re-plucks', () => {
  const mixSustaining = (notesSpec, decaySec = 0.85) => {
    const buf = new Float32Array(8192);
    for (const { midi, amp, ageSec = 0 } of notesSpec) {
      const f0 = midiToFreq(midi);
      const weights = [1.0, 0.7, 0.48, 0.3, 0.16];
      for (let h = 0; h < weights.length; h++) {
        const freq = f0 * (h + 1);
        if (freq > SR * 0.45) break;
        for (let i = 0; i < buf.length; i++) {
          const t = ageSec + i / SR;
          buf[i] += amp * Math.exp(-t / decaySec) * weights[h] * Math.sin((2 * Math.PI * freq * i) / SR);
        }
      }
    }
    return buf;
  };

  // 1. Two unmuted 4-note melodies/arpeggios where all previous strings keep ringing
  const feedStepFrames = (engine, buf, startMs, count = 4) => {
    let last = null;
    for (let f = 0; f < count; f++) {
      last = engine.processAudioFrame(buf, SR, startMs + f * 25);
    }
    return last;
  };

  for (const seqMidis of [[40, 55, 59, 64], [57, 60, 62, 76]]) {
    const engine = new PracticeEngine({ mode: 'wait' });
    engine.setSequence(makeSteps(seqMidis.map((m) => ({ label: `M${m}`, midis: [m] }))), 0);
    engine.start(0);
    const active = [];
    seqMidis.forEach((midi, idx) => {
      for (const prev of active) prev.amp *= 0.82;
      active.push({ midi, amp: 0.09, ageSec: 0 });
      const buf = mixSustaining(active);
      feedStepFrames(engine, buf, 100 + idx * 240, 4);
    });
    assert.equal(engine.isFinished, true, `Expected unmuted sequence ${seqMidis.join('-')} to finish`);
  }

  // 2. C Major chord sustaining into single D4 (62) without muting
  const chordToNote = new PracticeEngine({ mode: 'wait' });
  chordToNote.setSequence(makeSteps([
    { label: 'Cmaj', midis: [48, 52, 55, 60, 64] },
    { label: 'D4', midis: [62] },
  ]), 0);
  chordToNote.start(0);
  const cMajSpec = [48, 52, 55, 60, 64].map((m) => ({ midi: m, amp: 0.08 }));
  feedStepFrames(chordToNote, mixSustaining(cMajSpec), 100, 3);
  assert.equal(chordToNote.currentStepIdx, 1);
  const cMajPlusD4 = mixSustaining([
    ...cMajSpec.map((n) => ({ ...n, amp: 0.055 })),
    { midi: 62, amp: 0.09 },
  ]);
  feedStepFrames(chordToNote, cMajPlusD4, 300, 4);
  assert.equal(chordToNote.isFinished, true, 'Cmaj sustain into D4 must finish without muting');

  // 3. C Major chord sustaining while E4 (64) decays and is re-plucked without muting bass strings
  const chordToRepluck = new PracticeEngine({ mode: 'wait' });
  chordToRepluck.setSequence(makeSteps([
    { label: 'Cmaj', midis: [48, 52, 55, 60, 64] },
    { label: 'E4', midis: [64] },
  ]), 0);
  chordToRepluck.start(0);
  feedStepFrames(chordToRepluck, mixSustaining(cMajSpec), 100, 3);
  assert.equal(chordToRepluck.needsReattack, true);
  // Decaying Cmaj without re-plucking E4 must NOT auto-advance
  for (let k = 0; k < 4; k++) {
    const eAmp = 0.06 - k * 0.012;
    const dec = mixSustaining([
      { midi: 48, amp: 0.07 },
      { midi: 52, amp: 0.06 },
      { midi: 55, amp: 0.06 },
      { midi: 60, amp: 0.06 },
      { midi: 64, amp: eAmp },
    ]);
    chordToRepluck.processAudioFrame(dec, SR, 260 + k * 25);
  }
  assert.equal(chordToRepluck.currentStepIdx, 1, 'Decaying E4 inside Cmaj must wait for genuine re-pluck');
  // Re-plucking E4 while low Cmaj strings remain loud advances cleanly
  const repluckOverBass = mixSustaining([
    { midi: 48, amp: 0.07 },
    { midi: 52, amp: 0.06 },
    { midi: 55, amp: 0.06 },
    { midi: 60, amp: 0.06 },
    { midi: 64, amp: 0.11 },
  ]);
  feedStepFrames(chordToRepluck, repluckOverBass, 420, 4);
  assert.equal(chordToRepluck.isFinished, true, 'Re-plucked E4 over sustaining Cmaj bass must advance');

  // 4. E Minor bass strings bleeding into D Major, and C Major pivot into A Minor without muting
  const eminToDmaj = new PracticeEngine({ mode: 'wait' });
  eminToDmaj.setSequence(makeSteps([
    { label: 'Em', midis: [40, 47, 52, 55, 59, 64] },
    { label: 'D', midis: [50, 57, 62, 66] },
  ]), 0);
  eminToDmaj.start(0);
  const emBuf = mixSustaining([40, 47, 52, 55, 59, 64].map((m) => ({ midi: m, amp: 0.09 })));
  feedStepFrames(eminToDmaj, emBuf, 100, 3);
  assert.equal(eminToDmaj.currentStepIdx, 1);
  // Continuing to hold Em alone must NOT match D
  feedStepFrames(eminToDmaj, emBuf, 280, 3);
  assert.equal(eminToDmaj.isFinished, false);
  // Strumming D Major while Em bass strings [40, 47, 55] bleed must advance cleanly
  const dWithEmBleed = mixSustaining([
    { midi: 40, amp: 0.08 },
    { midi: 47, amp: 0.07 },
    { midi: 55, amp: 0.05 },
    { midi: 50, amp: 0.10 },
    { midi: 57, amp: 0.10 },
    { midi: 62, amp: 0.10 },
    { midi: 66, amp: 0.10 },
  ]);
  feedStepFrames(eminToDmaj, dWithEmBleed, 420, 3);
  assert.equal(eminToDmaj.isFinished, true, 'D Major over lingering Em bass must finish without muting');

  const cToAm = new PracticeEngine({ mode: 'wait' });
  cToAm.setSequence(makeSteps([
    { label: 'C', midis: [48, 52, 55, 60, 64] },
    { label: 'Am', midis: [45, 52, 57, 60, 64] },
  ]), 0);
  cToAm.start(0);
  feedStepFrames(cToAm, mixSustaining(cMajSpec), 100, 3);
  assert.equal(cToAm.needsReattack, false, 'Pivot chord transition C -> Am must not force mute/reattack');
  feedStepFrames(cToAm, mixSustaining([45, 52, 57, 60, 64].map((m) => ({ midi: m, amp: 0.09 }))), 280, 3);
  assert.equal(cToAm.isFinished, true);

  // 5. Re-plucking sustaining single note E4 (never silent!) completes step 2 while pure decay waits
  const repSingle = new PracticeEngine({ mode: 'wait' });
  repSingle.setSequence(makeSteps([{ label: 'E4-1', midis: [64] }, { label: 'E4-2', midis: [64] }]), 0);
  repSingle.start(0);
  const fE4 = midiToFreq(64);
  const singleStream = new Float32Array(Math.floor(SR * 0.55));
  for (let i = 0; i < singleStream.length; i++) {
    const t = i / SR;
    let env = 0;
    if (t >= 0.02) env += 0.12 * Math.exp(-(t - 0.02) / 0.8); // slow sustain, still loud (>0.08) at t=0.28!
    if (t >= 0.28) env += 0.10 * Math.exp(-(t - 0.28) / 0.8);
    if (env > 0) {
      singleStream[i] = env * (Math.sin(2 * Math.PI * fE4 * t) + 0.5 * Math.sin(4 * Math.PI * fE4 * t));
    }
  }
  for (let ms = 60; ms <= 250; ms += 20) {
    const end = Math.min(singleStream.length, Math.floor((ms / 1000) * SR));
    const frame = singleStream.subarray(Math.max(0, end - 8192), end);
    repSingle.processAudioFrame(frame, SR, ms);
  }
  assert.equal(repSingle.currentStepIdx, 1, 'First E4 pluck should advance to step 2 and hold during slow decay');
  let finishedAfterRepluck = false;
  for (let ms = 270; ms <= 500; ms += 20) {
    const end = Math.min(singleStream.length, Math.floor((ms / 1000) * SR));
    const frame = singleStream.subarray(Math.max(0, end - 8192), end);
    const res = repSingle.processAudioFrame(frame, SR, ms);
    if (res?.finished) {
      finishedAfterRepluck = true;
      break;
    }
  }
  assert.equal(finishedAfterRepluck, true, 'Re-plucking sustaining E4 without muting to silence must advance step 2');
});
