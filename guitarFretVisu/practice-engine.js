/**
 * Pure state machine & score persistence for interactive guitar practice
 * (Wait Mode & Rhythm Hero Mode). Zero DOM dependencies so it runs in Node tests.
 */

import {
  OnsetTracker,
  buildCoachingHint,
  computeRecentRms,
  detectMonophonicPitch,
  detectTargetNoteOverRing,
  measureTargetFundamentalAmp,
  midiToName,
  scoreChordMatch,
} from './pitch-detector.js';

const STORAGE_PREFIX = 'fretboardPractice:v1:';

function safeDefaultStorage() {
  try {
    return typeof globalThis !== 'undefined' && globalThis.localStorage
      ? globalThis.localStorage
      : null;
  } catch {
    return null;
  }
}

/**
 * Persists best star ratings and accuracy per song & arrangement configuration.
 */
export class ScoreStore {
  constructor(storage = safeDefaultStorage()) {
    this.storage = storage;
  }

  makeKey(meta = {}) {
    const title = String(meta.title || 'default').trim();
    const difficulty = meta.difficulty || 'hard';
    const tuningKey = meta.tuningKey || 'standard';
    const capo = Number(meta.capo || 0);
    const numSteps = Number(meta.numSteps || 0);
    return `${STORAGE_PREFIX}${title}|${difficulty}|${tuningKey}|c${capo}|n${numSteps}`;
  }

  getBest(meta) {
    if (!this.storage) return null;
    const key = this.makeKey(meta);
    try {
      const raw = typeof this.storage.getItem === 'function'
        ? this.storage.getItem(key)
        : this.storage.get?.(key);
      if (!raw) return null;
      const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
      if (!parsed || typeof parsed.stars !== 'number') return null;
      return parsed;
    } catch {
      return null;
    }
  }

  saveAttempt(meta, summary) {
    const prev = this.getBest(meta);
    const stars = Number(summary?.stars || 0);
    const accuracy = Number(summary?.accuracy || 0);
    const maxStreak = Number(summary?.maxStreak || 0);

    const isNewBest = !prev
      || stars > prev.stars
      || (stars === prev.stars && accuracy > prev.accuracy)
      || (stars === prev.stars && accuracy === prev.accuracy && maxStreak > prev.maxStreak);

    const record = {
      stars: Math.max(stars, prev?.stars || 0),
      accuracy: Math.max(accuracy, prev?.accuracy || 0),
      maxStreak: Math.max(maxStreak, prev?.maxStreak || 0),
      mode: isNewBest ? (summary?.mode || 'wait') : (prev?.mode || 'wait'),
      updatedAt: new Date().toISOString(),
    };

    if (this.storage) {
      const key = this.makeKey(meta);
      try {
        const serialized = JSON.stringify(record);
        if (typeof this.storage.setItem === 'function') {
          this.storage.setItem(key, serialized);
        } else if (typeof this.storage.set === 'function') {
          this.storage.set(key, serialized);
        }
      } catch {
        /* ignore quota or restricted storage errors */
      }
    }

    return { isNewBest, record };
  }
}

export function computeStars({ accuracy, mode, perfects, attempted }) {
  if (attempted <= 0) return 0;
  if (accuracy >= 0.95 && (mode === 'wait' || perfects / attempted >= 0.65)) return 3;
  if (accuracy >= 0.80) return 2;
  if (accuracy >= 0.60) return 1;
  return 0;
}

export class PracticeEngine {
  constructor(options = {}) {
    this.mode = options.mode === 'rhythm' ? 'rhythm' : 'wait';
    this.chordMode = options.chordMode === 'arpeggio' ? 'arpeggio' : 'strum';
    this.octaveLenient = Boolean(options.octaveLenient);
    this.rmsGate = options.rmsGate ?? 0.0035;
    this.latencyOffsetMs = options.latencyOffsetMs ?? 0;
    this.speed = options.speed ?? 1.0;

    this.onsetTracker = new OnsetTracker();
    this.steps = [];
    this.loopRange = null;
    this.resetSession(0);
  }

  setConfig(partial = {}) {
    if (partial.mode === 'wait' || partial.mode === 'rhythm') {
      this.mode = partial.mode;
    }
    if (partial.chordMode === 'strum' || partial.chordMode === 'arpeggio') {
      this.chordMode = partial.chordMode;
      this.partialMatchedMidis.clear();
      this.stablePitchMidi = null;
      this.stablePitchCount = 0;
      this.stablePitchStartMs = 0;
      this.stableChordCount = 0;
    }
    if (partial.octaveLenient !== undefined) {
      this.octaveLenient = Boolean(partial.octaveLenient);
    }
    if (partial.rmsGate !== undefined) {
      this.rmsGate = Math.max(0.001, Math.min(0.2, Number(partial.rmsGate) || 0.0035));
    }
    if (partial.latencyOffsetMs !== undefined) {
      this.latencyOffsetMs = Math.max(-150, Math.min(250, Number(partial.latencyOffsetMs) || 0));
    }
    if (partial.speed !== undefined) {
      this.speed = Math.max(0.4, Math.min(2.0, Number(partial.speed) || 1.0));
    }
  }

  setSequence(steps = [], startIdx = 0) {
    this.steps = Array.isArray(steps) ? steps : [];
    this.loopRange = null;
    this.resetSession(startIdx);
  }

  resetSession(startIdx = 0) {
    const safeIdx = this.steps.length
      ? Math.max(0, Math.min(this.steps.length - 1, startIdx))
      : 0;
    this.currentStepIdx = safeIdx;
    this.isRunning = false;
    this.isPaused = false;
    this.isFinished = false;
    this.partialMatchedMidis = new Set();
    this.liveMatchedMidis = new Set();
    this.needsReattack = false;
    this.reattackMinTargetAmp = Infinity;
    this.reattackArmed = false;
    this.recentCompletedSteps = [];
    this.lastAdvanceMs = -Infinity;
    this.stablePitchMidi = null;
    this.stablePitchCount = 0;
    this.stablePitchStartMs = 0;
    this.stableChordCount = 0;
    this.songTimeSec = this.steps[safeIdx]?.time_sec ?? 0;
    this.countInRemainingSec = 0;
    this.lastTickMs = null;
    this.loopPasses = 0;
    this.stats = {
      hits: 0,
      perfects: 0,
      goods: 0,
      misses: 0,
      skips: 0,
      streak: 0,
      maxStreak: 0,
    };
    this.stepResults = new Map();
    this.lastCoaching = { status: 'idle', text: 'Play the displayed note or chord…' };
    this.lastDetectedPitch = null;
    this.lastEvent = null;
    this.onsetTracker.reset();
  }

  start(nowMs = 0) {
    if (!this.steps.length) return;
    if (this.isFinished) {
      const startAt = this.loopRange ? this.loopRange.startIdx : 0;
      this.resetSession(startAt);
    }
    this.isRunning = true;
    this.isPaused = false;
    this.lastTickMs = nowMs;
    if (this.mode === 'rhythm') {
      this.songTimeSec = this.steps[this.currentStepIdx]?.time_sec ?? 0;
      this.countInRemainingSec = 2.1;
    }
  }

  pause() {
    if (!this.isRunning) return;
    this.isPaused = true;
  }

  resume(nowMs = 0) {
    if (!this.isRunning) {
      this.start(nowMs);
      return;
    }
    this.isPaused = false;
    this.lastTickMs = nowMs;
  }

  restart(nowMs = 0) {
    const startAt = this.loopRange ? this.loopRange.startIdx : 0;
    this.resetSession(startAt);
    this.start(nowMs);
  }

  goToStep(idx, nowMs = 0) {
    if (!this.steps.length) return;
    const clamped = Math.max(0, Math.min(this.steps.length - 1, idx));
    this.currentStepIdx = clamped;
    this.isFinished = false;
    this.partialMatchedMidis.clear();
    this.liveMatchedMidis.clear();
    this.stablePitchMidi = null;
    this.stablePitchCount = 0;
    this.stablePitchStartMs = 0;
    this.stableChordCount = 0;
    this.needsReattack = false;
    this.reattackMinTargetAmp = Infinity;
    this.reattackArmed = false;
    this.recentCompletedSteps = [];
    this.lastAdvanceMs = nowMs;
    this.songTimeSec = this.steps[clamped]?.time_sec ?? 0;
    this.lastTickMs = nowMs;
    if (this.mode === 'rhythm' && this.isRunning && !this.isPaused) {
      this.countInRemainingSec = 0.7;
    }
  }

  setLoopRange(startIdx, endIdx) {
    if (!this.steps.length) {
      this.loopRange = null;
      return null;
    }
    const maxIdx = this.steps.length - 1;
    const a = Math.max(0, Math.min(maxIdx, Math.min(startIdx, endIdx)));
    const b = Math.max(0, Math.min(maxIdx, Math.max(startIdx, endIdx)));
    this.loopRange = { startIdx: a, endIdx: b };
    if (this.currentStepIdx < a || this.currentStepIdx > b) {
      this.goToStep(a, this.lastTickMs ?? 0);
    }
    return this.loopRange;
  }

  clearLoop() {
    this.loopRange = null;
  }

  getCurrentStep() {
    return this.steps[this.currentStepIdx] || null;
  }

  getTargetMidis(step = this.getCurrentStep()) {
    if (!step || !Array.isArray(step.positions)) return [];
    const unique = [];
    for (const p of step.positions) {
      if (Number.isFinite(p?.midi) && !unique.includes(p.midi)) {
        unique.push(p.midi);
      }
    }
    return unique;
  }

  getEffectiveSongTimeSec() {
    return (
      this.songTimeSec
      - this.countInRemainingSec * this.speed
      - (this.latencyOffsetMs / 1000) * this.speed
    );
  }

  _pitchKey(midi) {
    return this.octaveLenient ? (((midi % 12) + 12) % 12) : Math.round(midi);
  }

  _stepRequiresReattack(stepA, stepB) {
    const midisA = this.getTargetMidis(stepA);
    const midisB = this.getTargetMidis(stepB);
    if (!midisA.length || !midisB.length) return false;
    const keysA = new Set(midisA.map((m) => this._pitchKey(m)));
    let overlap = 0;
    for (const m of midisB) {
      if (keysA.has(this._pitchKey(m))) overlap++;
    }
    if (midisB.length <= 3) {
      return overlap === midisB.length;
    }
    return overlap >= Math.ceil(midisB.length * 0.75);
  }

  _getLingeringMidis(nowMs) {
    this.recentCompletedSteps = this.recentCompletedSteps.filter(
      (entry) => (nowMs - entry.timeMs) <= 4500
    );
    const seen = new Set();
    for (const entry of this.recentCompletedSteps) {
      for (const m of entry.midis) seen.add(m);
    }
    return [...seen];
  }

  _advanceToNextStep(nowMs, resultKind, judgment = null) {
    const completedIdx = this.currentStepIdx;
    const completedStep = this.steps[completedIdx];
    this.stepResults.set(completedIdx, resultKind);
    this.partialMatchedMidis.clear();
    this.liveMatchedMidis.clear();
    this.stablePitchMidi = null;
    this.stablePitchCount = 0;
    this.stablePitchStartMs = 0;
    this.stableChordCount = 0;
    this.reattackMinTargetAmp = Infinity;
    this.reattackArmed = false;
    this.lastAdvanceMs = nowMs;

    if (resultKind !== 'skip' && resultKind !== 'miss') {
      const completedMidis = this.getTargetMidis(completedStep);
      if (completedMidis.length) {
        this.recentCompletedSteps.push({ midis: completedMidis, timeMs: nowMs });
        if (this.recentCompletedSteps.length > 8) {
          this.recentCompletedSteps.shift();
        }
      }
    }

    let wrappedLoop = false;
    if (this.loopRange && completedIdx >= this.loopRange.endIdx) {
      this.currentStepIdx = this.loopRange.startIdx;
      this.loopPasses++;
      wrappedLoop = true;
      for (let i = this.loopRange.startIdx; i <= this.loopRange.endIdx; i++) {
        this.stepResults.delete(i);
      }
      if (this.mode === 'rhythm') {
        this.songTimeSec = this.steps[this.currentStepIdx]?.time_sec ?? 0;
        this.countInRemainingSec = 0.7;
      }
    } else if (completedIdx + 1 >= this.steps.length) {
      this.isFinished = true;
      this.isRunning = false;
      this.needsReattack = false;
    } else {
      this.currentStepIdx = completedIdx + 1;
    }

    if (!this.isFinished) {
      const nextStep = this.steps[this.currentStepIdx];
      this.needsReattack = this._stepRequiresReattack(completedStep, nextStep);
    }

    const evt = {
      event: resultKind === 'miss' ? 'miss' : (resultKind === 'skip' ? 'skip' : 'hit'),
      resultKind,
      judgment,
      completedStepIdx: completedIdx,
      completedStep,
      nextStepIdx: this.currentStepIdx,
      wrappedLoop,
      finished: this.isFinished,
      nowMs,
    };
    this.lastEvent = evt;
    return evt;
  }

  _recordHit(nowMs, judgment = 'hit') {
    this.stats.hits++;
    if (judgment === 'perfect') this.stats.perfects++;
    else if (judgment === 'good') this.stats.goods++;
    this.stats.streak++;
    if (this.stats.streak > this.stats.maxStreak) {
      this.stats.maxStreak = this.stats.streak;
    }
    const resultKind = judgment === 'perfect' || judgment === 'good' ? judgment : 'hit';
    const targetNames = this.getTargetMidis().map((m) => midiToName(m)).join(' + ');
    this.lastCoaching = {
      status: 'hit',
      text: judgment === 'perfect'
        ? `Perfect! (${targetNames})`
        : judgment === 'good'
          ? `Good (${targetNames})`
          : `Nice! (${targetNames})`,
    };
    return this._advanceToNextStep(nowMs, resultKind, judgment);
  }

  skipStep(nowMs = 0) {
    if (!this.steps.length || this.isFinished) return null;
    this.stats.skips++;
    this.stats.streak = 0;
    this.lastCoaching = { status: 'idle', text: 'Step skipped' };
    return this._advanceToNextStep(nowMs, 'skip', 'skip');
  }

  /**
   * Advance Rhythm Hero clock and register missed notes beyond -260 ms.
   */
  tick(nowMs) {
    const events = [];
    if (!this.isRunning || this.isPaused || this.isFinished || !this.steps.length) {
      this.lastTickMs = nowMs;
      return events;
    }
    if (this.mode !== 'rhythm') {
      this.lastTickMs = nowMs;
      return events;
    }

    const prevMs = this.lastTickMs ?? nowMs;
    const dt = Math.max(0, (nowMs - prevMs) / 1000);
    this.lastTickMs = nowMs;

    if (this.countInRemainingSec > 0) {
      if (dt <= this.countInRemainingSec) {
        this.countInRemainingSec -= dt;
        return events;
      }
      const overflow = dt - this.countInRemainingSec;
      this.countInRemainingSec = 0;
      this.songTimeSec += overflow * this.speed;
    } else {
      this.songTimeSec += dt * this.speed;
    }

    const effectiveSongTime = this.getEffectiveSongTimeSec();
    while (!this.isFinished) {
      const step = this.getCurrentStep();
      if (!step) break;
      const wallDeltaSec = (step.time_sec - effectiveSongTime) / this.speed;
      if (wallDeltaSec >= -0.26) break;

      this.stats.misses++;
      this.stats.streak = 0;
      this.lastCoaching = { status: 'wrong', text: `Missed (${step.label || ''})` };
      const evt = this._advanceToNextStep(nowMs, 'miss', 'miss');
      events.push(evt);
      if (evt.wrappedLoop || evt.finished) break;
    }

    return events;
  }

  _judgeRhythmHit(nowMs) {
    const step = this.getCurrentStep();
    if (!step) return null;
    const effectiveSongTime = this.getEffectiveSongTimeSec();
    const wallDeltaSec = (step.time_sec - effectiveSongTime) / this.speed;
    const absDelta = Math.abs(wallDeltaSec);
    if (absDelta > 0.26) {
      return null;
    }
    const judgment = absDelta <= 0.12 ? 'perfect' : 'good';
    return this._recordHit(nowMs, judgment);
  }

  /**
   * Process a virtual guitar note (from clicking the on-screen fretboard).
   * Always returns `{ event, ... }` or `null`.
   */
  processVirtualNote(input, nowMs = 0) {
    if (!this.isRunning || this.isPaused || this.isFinished || !this.steps.length) return null;
    const midi = typeof input === 'number' ? Math.round(input) : Math.round(input?.midi);
    if (!Number.isFinite(midi)) return null;

    const step = this.getCurrentStep();
    const targetMidis = this.getTargetMidis(step);
    if (!targetMidis.length) return null;

    const matchingTargets = targetMidis.filter((t) => this._pitchKey(t) === this._pitchKey(midi));
    if (!matchingTargets.length) {
      this.lastCoaching = buildCoachingHint(
        { midi, cents: 0 },
        step.positions,
        { octaveLenient: this.octaveLenient },
      );
      return { event: 'wrong', coaching: this.lastCoaching };
    }

    if (this.mode === 'rhythm') {
      if (targetMidis.length === 1) {
        return this._judgeRhythmHit(nowMs) || {
          event: 'early',
          coaching: { status: 'near', text: `Too early for ${midiToName(midi)} — wait for the line` },
        };
      }
      for (const t of matchingTargets) this.partialMatchedMidis.add(t);
      const allMatched = targetMidis.every((t) => this.partialMatchedMidis.has(t));
      if (allMatched) {
        return this._judgeRhythmHit(nowMs) || {
          event: 'early',
          coaching: { status: 'near', text: 'Too early — wait for the line' },
        };
      }
      this.lastCoaching = {
        status: 'close',
        text: `Chord: ${this.partialMatchedMidis.size}/${targetMidis.length} notes`,
      };
      return { event: 'partial', matchedMidis: [...this.partialMatchedMidis] };
    }

    // Wait Mode virtual click: accumulate chord notes or complete single notes immediately
    for (const t of matchingTargets) this.partialMatchedMidis.add(t);
    const allMatched = targetMidis.every((t) => this.partialMatchedMidis.has(t));
    if (allMatched) {
      return this._recordHit(nowMs, 'hit');
    }

    this.lastCoaching = {
      status: 'close',
      text: `Chord: ${this.partialMatchedMidis.size}/${targetMidis.length} notes (${midiToName(midi)} ✓)`,
    };
    return {
      event: 'partial',
      matchedMidis: [...this.partialMatchedMidis],
      coaching: this.lastCoaching,
    };
  }

  /**
   * Process a live PCM audio frame from microphone (or synthetic test buffer).
   */
  processAudioFrame(samples, sampleRate, nowMs = 0) {
    if (!this.isRunning || this.isPaused || this.isFinished || !this.steps.length) {
      return null;
    }

    const fastRms = computeRecentRms(samples, 1024);
    const recentRms = computeRecentRms(samples, 2048);
    const rms = Math.max(fastRms, recentRms);
    const onset = this.onsetTracker.update(fastRms, nowMs, this.rmsGate, samples);
    const lingeringMidis = this._getLingeringMidis(nowMs);

    const step = this.getCurrentStep();
    const targetMidis = this.getTargetMidis(step);
    if (!step || !targetMidis.length) return null;

    if (rms < this.rmsGate) {
      this.stablePitchMidi = null;
      this.stablePitchCount = 0;
      this.stablePitchStartMs = 0;
      this.stableChordCount = 0;
      this.lastDetectedPitch = null;
      this.liveMatchedMidis.clear();
      this.lastCoaching = { status: 'idle', text: 'Play the displayed note or chord…' };
      return { event: 'silent', rms, onset };
    }

    const detectedPitch = detectMonophonicPitch(samples, sampleRate, {
      rmsGate: this.rmsGate,
    });
    this.lastDetectedPitch = detectedPitch;

    if (this.mode === 'wait' && nowMs - this.lastAdvanceMs < 110) {
      if (detectedPitch) {
        this.lastCoaching = buildCoachingHint(detectedPitch, step.positions, {
          octaveLenient: this.octaveLenient,
        });
      }
      return { event: 'settling', rms, onset, detectedPitch };
    }

    if (this.needsReattack && !this.onsetTracker.hasReattackSince(this.lastAdvanceMs)) {
      let targetReattacked = false;
      const targetAmp = measureTargetFundamentalAmp(samples, sampleRate, targetMidis);
      if (targetAmp > 0) {
        if (targetAmp < this.reattackMinTargetAmp) {
          this.reattackMinTargetAmp = targetAmp;
          this.reattackArmed = true;
        } else if (
          this.reattackArmed
          && targetAmp > Math.max(this.rmsGate * 0.9, this.reattackMinTargetAmp * 1.38)
        ) {
          this.onsetTracker.lastOnsetMs = nowMs;
          this.reattackMinTargetAmp = Infinity;
          this.reattackArmed = false;
          targetReattacked = true;
        }
      }
      if (!targetReattacked) {
        if (detectedPitch) {
          this.lastCoaching = {
            status: 'close',
            text: `Pluck again (${midiToName(targetMidis[0])})`,
          };
        }
        return { event: 'awaiting_reattack', rms, onset, detectedPitch };
      }
    }

    // Case 1: Single note OR Arpeggio mode -> monophonic pitch tracking + sustain-tolerant tonal fallback
    if (targetMidis.length === 1 || this.chordMode === 'arpeggio') {
      let activePitch = detectedPitch;
      let pitchClean = activePitch !== null
        && Math.abs(activePitch.cents) <= 45
        && activePitch.clarity >= 0.78;
      let matchingTargets = activePitch
        ? targetMidis.filter((t) => this._pitchKey(t) === this._pitchKey(activePitch.midi))
        : [];

      if (!pitchClean || !matchingTargets.length) {
        const remainingTargets = this.chordMode === 'arpeggio' && targetMidis.length > 1
          ? targetMidis.filter((t) => !this.partialMatchedMidis.has(t))
          : targetMidis;
        const polyRescue = detectTargetNoteOverRing(
          samples,
          sampleRate,
          remainingTargets.length ? remainingTargets : targetMidis,
          {
            rmsGate: this.rmsGate,
            octaveLenient: this.octaveLenient,
            detectedPitch,
            lingeringMidis,
          },
        );
        if (polyRescue) {
          activePitch = polyRescue;
          this.lastDetectedPitch = activePitch;
          pitchClean = true;
          matchingTargets = targetMidis.filter(
            (t) => this._pitchKey(t) === this._pitchKey(activePitch.midi)
          );
        }
      }

      if (!activePitch) {
        this.stablePitchMidi = null;
        this.stablePitchCount = 0;
        this.stablePitchStartMs = 0;
        return { event: 'unvoiced', rms, onset };
      }

      if (pitchClean && this.stablePitchMidi === activePitch.midi) {
        this.stablePitchCount++;
      } else if (pitchClean) {
        this.stablePitchMidi = activePitch.midi;
        this.stablePitchCount = 1;
        this.stablePitchStartMs = nowMs;
      } else {
        this.stablePitchMidi = null;
        this.stablePitchCount = 0;
        this.stablePitchStartMs = 0;
      }

      this.lastCoaching = buildCoachingHint(activePitch, step.positions, {
        octaveLenient: this.octaveLenient,
      });

      const minFrames = this.mode === 'rhythm'
        ? 1
        : (activePitch.fromPolyFallback ? 3 : 2);
      const minStableMs = this.mode === 'rhythm'
        ? 0
        : (activePitch.fromPolyFallback ? 45 : 28);
      const stableDurationMs = nowMs - this.stablePitchStartMs;
      if (!matchingTargets.length || !pitchClean || this.stablePitchCount < minFrames || stableDurationMs < minStableMs) {
        return {
          event: matchingTargets.length && pitchClean ? 'tracking' : 'mismatch',
          rms,
          onset,
          detectedPitch: activePitch,
          coaching: this.lastCoaching,
        };
      }

      if (this.mode === 'rhythm') {
        if (targetMidis.length === 1) {
          const judged = this._judgeRhythmHit(nowMs);
          if (judged) return judged;
          return { event: 'outside_window', rms, onset, detectedPitch: activePitch };
        }
        for (const t of matchingTargets) this.partialMatchedMidis.add(t);
        if (targetMidis.every((t) => this.partialMatchedMidis.has(t))) {
          return this._judgeRhythmHit(nowMs) || { event: 'outside_window', rms, onset, detectedPitch: activePitch };
        }
        return { event: 'partial', matchedMidis: [...this.partialMatchedMidis], detectedPitch: activePitch };
      }

      // Wait Mode
      for (const t of matchingTargets) this.partialMatchedMidis.add(t);
      if (targetMidis.every((t) => this.partialMatchedMidis.has(t))) {
        return this._recordHit(nowMs, 'hit');
      }

      this.stablePitchCount = 0;
      this.stablePitchStartMs = 0;
      this.lastCoaching = {
        status: 'close',
        text: `Arpeggio: ${this.partialMatchedMidis.size}/${targetMidis.length} notes (${midiToName(activePitch.midi)} ✓)`,
      };
      return {
        event: 'partial',
        matchedMidis: [...this.partialMatchedMidis],
        detectedPitch: activePitch,
        coaching: this.lastCoaching,
      };
    }

    // Case 2: Multi-note chord in Strum mode -> polyphonic FFT harmonic matcher
    const chordRes = scoreChordMatch(samples, sampleRate, targetMidis, {
      rmsGate: this.rmsGate,
      octaveLenient: this.octaveLenient,
      lingeringMidis,
    });

    this.liveMatchedMidis = new Set(chordRes.matchedMidis);
    if (chordRes.matched) {
      this.stableChordCount++;
      const requiredChordFrames = this.mode === 'rhythm'
        ? 1
        : (chordRes.confidence >= 0.80 && onset.isOnset ? 1 : 2);

      if (this.stableChordCount >= requiredChordFrames) {
        if (this.mode === 'rhythm') {
          return this._judgeRhythmHit(nowMs) || {
            event: 'outside_window',
            rms,
            onset,
            chordRes,
          };
        }
        return this._recordHit(nowMs, 'hit');
      }
      this.lastCoaching = {
        status: 'close',
        text: `Chord detected (${chordRes.matchedMidis.length}/${targetMidis.length})…`,
      };
      return { event: 'tracking_chord', rms, onset, chordRes };
    }

    this.stableChordCount = 0;
    if (chordRes.matchedMidis.length > 0) {
      const missingText = chordRes.missingMidis.map((m) => midiToName(m)).join(', ');
      this.lastCoaching = {
        status: 'near',
        text: `Partial chord (${chordRes.matchedMidis.length}/${targetMidis.length}) — missing ${missingText}`,
      };
    } else if (detectedPitch) {
      this.lastCoaching = buildCoachingHint(detectedPitch, step.positions, {
        octaveLenient: this.octaveLenient,
      });
    } else {
      const expected = targetMidis.map((m) => midiToName(m)).join(' + ');
      this.lastCoaching = {
        status: 'wrong',
        text: `Different chord detected — expected ${expected}`,
      };
    }

    return {
      event: 'mismatch',
      rms,
      onset,
      chordRes,
      detectedPitch,
      coaching: this.lastCoaching,
    };
  }

  getActiveMatchedMidis() {
    if (this.chordMode === 'arpeggio' || this.partialMatchedMidis.size > 0) {
      return this.partialMatchedMidis;
    }
    return this.liveMatchedMidis;
  }

  getSummary() {
    const attempted = this.stats.hits + this.stats.misses + this.stats.skips;
    const accuracy = attempted > 0 ? this.stats.hits / attempted : 0;
    const stars = computeStars({
      accuracy,
      mode: this.mode,
      perfects: this.stats.perfects,
      attempted,
    });
    return {
      mode: this.mode,
      chordMode: this.chordMode,
      totalSteps: this.steps.length,
      attempted,
      hits: this.stats.hits,
      perfects: this.stats.perfects,
      goods: this.stats.goods,
      misses: this.stats.misses,
      skips: this.stats.skips,
      streak: this.stats.streak,
      maxStreak: this.stats.maxStreak,
      accuracy,
      accuracyPct: Math.round(accuracy * 100),
      stars,
      loopPasses: this.loopPasses,
    };
  }
}
