/**
 * Pure audio DSP helpers for guitar practice mode (zero DOM dependencies).
 * Provides DC-removed YIN with spectral fundamental verification for monophonic
 * notes, cached zero-padded radix-2 FFT, iterative harmonic matching pursuit for
 * polyphonic chords, onset re-attack tracking, and French coaching hints.
 */

export const NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

const HARMONIC_WEIGHTS = [1.0, 0.72, 0.50, 0.34, 0.22, 0.14];
const SUB_DECAY = [1.0, 0.85, 0.70, 0.55, 0.40, 0.30];
const MIN_CHORD_MIDI = 36; // C2 (covers low Drop D / Eb tunings)
const MAX_CHORD_MIDI = 89; // F6 (covers 19th+ fret high E)

const fftTablesCache = new Map();

function getFftTables(winLen, fftSize) {
  const key = `${winLen}:${fftSize}`;
  let entry = fftTablesCache.get(key);
  if (entry) return entry;

  const hann = new Float64Array(winLen);
  const denom = Math.max(1, winLen - 1);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
  }

  const bitRev = new Uint32Array(fftSize);
  const bits = Math.round(Math.log2(fftSize));
  for (let i = 0; i < fftSize; i++) {
    let r = 0;
    let x = i;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }

  entry = {
    hann,
    bitRev,
    re: new Float64Array(fftSize),
    im: new Float64Array(fftSize),
  };
  fftTablesCache.set(key, entry);
  return entry;
}

function medianOf(values) {
  if (!values.length) return 1e-6;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Convert a MIDI note number to frequency in Hz (A4 = 440 Hz).
 */
export function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/**
 * Convert a frequency in Hz to a continuous MIDI note number.
 */
export function freqToMidiFloat(freq) {
  return 69 + 12 * Math.log2(freq / 440);
}

/**
 * Convert an integer MIDI note number to a pitch name such as "E2" or "C#4".
 */
export function midiToName(midi) {
  const rounded = Math.round(midi);
  const octave = Math.floor(rounded / 12) - 1;
  const noteName = NOTES[((rounded % 12) + 12) % 12];
  return `${noteName}${octave}`;
}

/**
 * Compute zero-mean root-mean-square amplitude for a buffer of audio samples
 * so hardware DC offset never fakes a loud signal on the meter or noise gate.
 */
export function computeRms(samples) {
  if (!samples || samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i];
  }
  const mean = sum / samples.length;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const d = samples[i] - mean;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / samples.length);
}

/**
 * Compute DC-removed, Hann-windowed, zero-padded radix-2 FFT magnitude spectrum.
 * Reuses cached trigonometry/bit-reversal tables and scratch buffers per `(winLen, fftSize)`.
 */
export function computeZeroPaddedSpectrum(samples, winLen = 4096, fftSize = 8192) {
  if (!samples || samples.length < 16) {
    return { magnitudes: new Float32Array(0), fftSize: 0, rms: 0 };
  }

  let pow2Fft = 1;
  while (pow2Fft * 2 <= fftSize) pow2Fft *= 2;
  if (pow2Fft < 16) {
    return { magnitudes: new Float32Array(0), fftSize: 0, rms: 0 };
  }

  const n = Math.min(samples.length, winLen, pow2Fft);
  const start = samples.length - n;

  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += samples[start + i];
  }
  mean /= n;

  const { hann, bitRev, re, im } = getFftTables(n, pow2Fft);
  re.fill(0);
  im.fill(0);

  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const d = samples[start + i] - mean;
    sumSq += d * d;
    re[bitRev[i]] = d * hann[i];
  }
  const rms = Math.sqrt(sumSq / n);

  for (let size = 2; size <= pow2Fft; size <<= 1) {
    const half = size >> 1;
    const theta = (-2 * Math.PI) / size;
    const wStepRe = Math.cos(theta);
    const wStepIm = Math.sin(theta);

    for (let block = 0; block < pow2Fft; block += size) {
      let wRe = 1;
      let wIm = 0;
      for (let k = 0; k < half; k++) {
        const evenIdx = block + k;
        const oddIdx = evenIdx + half;
        const tRe = wRe * re[oddIdx] - wIm * im[oddIdx];
        const tIm = wRe * im[oddIdx] + wIm * re[oddIdx];

        re[oddIdx] = re[evenIdx] - tRe;
        im[oddIdx] = im[evenIdx] - tIm;
        re[evenIdx] += tRe;
        im[evenIdx] += tIm;

        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }

  const halfBins = pow2Fft >> 1;
  const magnitudes = new Float32Array(halfBins);
  const scale = 2 / n;
  for (let i = 0; i < halfBins; i++) {
    magnitudes[i] = Math.hypot(re[i], im[i]) * scale;
  }

  return { magnitudes, fftSize: pow2Fft, rms };
}

/**
 * Compute Hann-windowed magnitude spectrum over the largest power-of-2 length <= samples.length.
 */
export function computeMagnitudeSpectrum(samples) {
  if (!samples || samples.length < 16) {
    return { magnitudes: new Float32Array(0), fftSize: 0 };
  }
  let fftSize = 1;
  while (fftSize * 2 <= samples.length) {
    fftSize *= 2;
  }
  const { magnitudes } = computeZeroPaddedSpectrum(samples, fftSize, fftSize);
  return { magnitudes, fftSize };
}

/**
 * Extract strict local spectral peaks with log-magnitude parabolic frequency interpolation.
 */
export function extractSpectralPeaks(samples, sampleRate, winLen = 4096, fftSize = 8192) {
  const { magnitudes, fftSize: actualFft, rms } = computeZeroPaddedSpectrum(samples, winLen, fftSize);
  if (!actualFft || !sampleRate) {
    return { peaks: [], noiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const binHz = sampleRate / actualFft;
  const bMin = Math.max(2, Math.floor(65 / binHz));
  const bMax = Math.min(magnitudes.length - 2, Math.ceil(4500 / binHz));
  if (bMax <= bMin) {
    return { peaks: [], noiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const bandVals = [];
  let maxMag = 0;
  for (let b = bMin; b <= bMax; b++) {
    const v = magnitudes[b];
    bandVals.push(v);
    if (v > maxMag) maxMag = v;
  }

  const noiseFloor = Math.max(1e-6, medianOf(bandVals));
  const peakFloor = Math.max(noiseFloor * 2.5, maxMag * 0.015);

  const peaks = [];
  for (let b = bMin; b <= bMax; b++) {
    const m0 = magnitudes[b - 1];
    const m1 = magnitudes[b];
    const m2 = magnitudes[b + 1];
    if (m1 >= m0 && m1 >= m2 && m1 > peakFloor) {
      const l0 = Math.log(m0 + 1e-12);
      const l1 = Math.log(m1 + 1e-12);
      const l2 = Math.log(m2 + 1e-12);
      const denom = l0 - 2 * l1 + l2;
      const shift = Math.abs(denom) > 1e-12
        ? Math.max(-0.5, Math.min(0.5, (0.5 * (l0 - l2)) / denom))
        : 0;
      peaks.push({
        freq: (b + shift) * binHz,
        amp: m1,
        res: m1,
      });
    }
  }

  return { peaks, noiseFloor, peakFloor, maxMag, rms };
}

function findPeakNear(peaks, hz, tolRatio = 0.025, useAmp = false) {
  const lo = hz * (1 - tolRatio);
  const hi = hz * (1 + tolRatio);
  let bestIdx = -1;
  let bestVal = 0;
  for (let i = 0; i < peaks.length; i++) {
    const f = peaks[i].freq;
    if (f < lo) continue;
    if (f > hi) break;
    const val = useAmp ? peaks[i].amp : peaks[i].res;
    if (val > bestVal) {
      bestVal = val;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Detect a single guitar note using DC-removed YIN + parabolic interpolation,
 * cross-checked against a 2048->4096 spectrum on the same 46 ms window to prevent
 * GCD sub-harmonic false locks when a previous string is still ringing.
 * Returns `{ frequency, midiFloat, midi, cents, clarity, rms }` or `null`.
 */
export function detectMonophonicPitch(samples, sampleRate, options = {}) {
  if (!samples || !samples.length || !sampleRate) return null;
  const minFreq = options.minFreq ?? 65;
  const maxFreq = options.maxFreq ?? 1600;
  const yinThreshold = options.yinThreshold ?? 0.20;
  const rmsGate = options.rmsGate ?? 0.004;
  const windowSize = options.windowSize ?? 2048;

  const n = Math.min(samples.length, windowSize);
  if (n < 64) return null;

  const start = samples.length - n;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += samples[start + i];
  }
  mean /= n;

  const centered = new Float32Array(n);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const d = samples[start + i] - mean;
    centered[i] = d;
    sumSq += d * d;
  }
  const rms = Math.sqrt(sumSq / n);
  if (rms < rmsGate) return null;

  const halfLen = Math.floor(n / 2);
  const tauMin = Math.max(2, Math.floor(sampleRate / maxFreq));
  const tauMax = Math.min(halfLen - 2, Math.ceil(sampleRate / minFreq));
  if (tauMax <= tauMin) return null;

  const diff = new Float64Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    for (let j = 0; j < halfLen; j++) {
      const delta = centered[j] - centered[j + tau];
      sum += delta * delta;
    }
    diff[tau] = sum;
  }

  const cmndf = new Float64Array(tauMax + 1);
  cmndf[0] = 1;
  let runningSum = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    runningSum += diff[tau];
    cmndf[tau] = runningSum > 0 ? (diff[tau] * tau) / runningSum : 1;
  }

  let bestTau = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if (cmndf[tau] < yinThreshold) {
      while (tau + 1 <= tauMax && cmndf[tau + 1] < cmndf[tau]) {
        tau++;
      }
      bestTau = tau;
      break;
    }
  }

  if (bestTau === -1) {
    let globalMinTau = tauMin;
    for (let tau = tauMin + 1; tau <= tauMax; tau++) {
      if (cmndf[tau] < cmndf[globalMinTau]) {
        globalMinTau = tau;
      }
    }
    if (cmndf[globalMinTau] < 0.30) {
      bestTau = globalMinTau;
    } else {
      return null;
    }
  }

  let refinedTau = bestTau;
  if (bestTau > 1 && bestTau < tauMax) {
    const y0 = cmndf[bestTau - 1];
    const y1 = cmndf[bestTau];
    const y2 = cmndf[bestTau + 1];
    const denom = 2 * (y0 - 2 * y1 + y2);
    if (Math.abs(denom) > 1e-12) {
      const shift = (y0 - y2) / denom;
      refinedTau = bestTau + Math.max(-0.5, Math.min(0.5, shift));
    }
  }

  let frequency = sampleRate / refinedTau;
  if (!Number.isFinite(frequency) || frequency < minFreq * 0.9 || frequency > maxFreq * 1.1) {
    return null;
  }

  const clarity = Math.max(0, Math.min(1, 1 - cmndf[bestTau]));

  // Verify YIN fundamental in the spectrum of the exact same short window
  if (n >= 256) {
    let fftSize = 4096;
    while (fftSize < n * 2) fftSize *= 2;
    const { peaks, noiseFloor, peakFloor, maxMag } = extractSpectralPeaks(centered, sampleRate, n, fftSize);
    if (peaks.length > 0) {
      const f1Idx = findPeakNear(peaks, frequency, 0.035, true);
      const f1Amp = f1Idx >= 0 ? peaks[f1Idx].amp : 0;
      const minFund = noiseFloor * 2.5;
      if (f1Amp < minFund) {
        const f2Idx = findPeakNear(peaks, frequency * 2, 0.035, true);
        const f2Amp = f2Idx >= 0 ? peaks[f2Idx].amp : 0;
        const f3Idx = findPeakNear(peaks, frequency * 3, 0.035, true);
        const f3Amp = f3Idx >= 0 ? peaks[f3Idx].amp : 0;
        // Both 2*f0 and 3*f0 present on a low string proves f0 is a genuine bass note (e.g. rolled-off E2)
        const isBassSeries = frequency < 200 && f2Amp > Math.max(noiseFloor * 4.0, peakFloor) && f3Amp > f2Amp * 0.25;
        if (!isBassSeries) {
          let bestMult = null;
          for (const mult of [2, 3, 4]) {
            const candHz = frequency * mult;
            if (candHz > maxFreq) break;
            const i1 = findPeakNear(peaks, candHz, 0.035, true);
            if (i1 < 0) continue;
            const p1 = peaks[i1];
            const i2 = findPeakNear(peaks, candHz * 2, 0.035, true);
            const p2Amp = i2 >= 0 ? peaks[i2].amp : 0;
            const p1Strong = p1.amp > Math.max(noiseFloor * 4.0, maxMag * 0.03);
            const harmonicOk = p2Amp > peakFloor || p1.amp > Math.max(noiseFloor * 8.0, maxMag * 0.08);
            if (p1Strong && harmonicOk) {
              const sc = p1.amp + 0.6 * p2Amp;
              if (!bestMult || sc > bestMult.sc) {
                bestMult = { sc, freq: p1.freq };
              }
            }
          }
          if (bestMult) {
            frequency = bestMult.freq;
          }
        }
      }
    }
  }

  const midiFloat = freqToMidiFloat(frequency);
  const midi = Math.round(midiFloat);
  const cents = Math.round((midiFloat - midi) * 100);

  return { frequency, midiFloat, midi, cents, clarity, rms };
}

/**
 * Estimate active polyphonic guitar voices using iterative harmonic matching pursuit
 * on interpolated spectral peaks (`4096 -> 8192` zero-padded FFT).
 */
export function estimatePolyphonicPitches(samples, sampleRate, options = {}) {
  const winLen = options.winLen ?? 4096;
  const fftSize = options.fftSize ?? 8192;
  const rmsGate = options.rmsGate ?? 0.004;

  if (!samples || !samples.length || !sampleRate) {
    return { notes: [], peaks: [], noiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms: 0 };
  }

  const tail = samples.length > winLen ? samples.subarray(samples.length - winLen) : samples;
  const rms = computeRms(tail);
  if (rms < rmsGate) {
    return { notes: [], peaks: [], noiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const { peaks, noiseFloor, peakFloor, maxMag } = extractSpectralPeaks(samples, sampleRate, winLen, fftSize);
  if (!peaks.length) {
    return { notes: [], peaks, noiseFloor, peakFloor, maxMag, rms };
  }

  const minMidi = options.minMidi ?? MIN_CHORD_MIDI;
  const maxMidi = options.maxMidi ?? MAX_CHORD_MIDI;
  const found = [];
  const usedMidi = new Set();

  for (let iter = 0; iter < 6; iter++) {
    let bestM = -1;
    let bestScore = 0;
    let bestIndices = null;
    let bestH1 = 0;
    let bestFreq = 0;

    for (let m = minMidi; m <= maxMidi; m++) {
      if (usedMidi.has(m)) continue;
      const f0 = midiToFreq(m);
      const indices = [];
      let score = 0;
      let active = 0;
      let h1Amp = 0;
      let h1Freq = f0;
      let oddActive = 0;
      let h2Amp = 0;

      for (let h = 1; h <= 6; h++) {
        const hf = f0 * h;
        if (hf > 4400) break;
        const idx = findPeakNear(peaks, hf, 0.024, false);
        if (idx >= 0 && peaks[idx].res > peakFloor) {
          const amp = peaks[idx].res;
          score += HARMONIC_WEIGHTS[h - 1] * amp;
          active++;
          if (h === 1) {
            h1Amp = amp;
            h1Freq = peaks[idx].freq;
          }
          if (h === 2) h2Amp = amp;
          if (h % 2 === 1) oddActive++;
          indices.push([h, idx]);
        }
      }

      const valid = (h1Amp > Math.max(noiseFloor * 3.0, peakFloor) && (active >= 2 || h1Amp > noiseFloor * 8.0))
        || (m < 50 && h1Amp > noiseFloor * 1.2 && active >= 3 && oddActive >= 1);
      if (!valid) continue;
      if (m >= 50 && h2Amp > 0 && h1Amp < h2Amp * 0.16) continue;

      if (score > bestScore) {
        bestScore = score;
        bestM = m;
        bestIndices = indices;
        bestH1 = h1Amp;
        bestFreq = h1Freq;
      }
    }

    if (bestM < 0) break;
    if (found.length > 0 && bestScore < found[0].score * 0.08) break;
    if (bestScore < Math.max(noiseFloor * 6.0, maxMag * 0.04)) break;

    found.push({ midi: bestM, score: bestScore, h1: bestH1, freq: bestFreq });
    usedMidi.add(bestM);

    const refAmp = Math.max(bestH1, bestScore * 0.45);
    for (const [h, idx] of bestIndices) {
      const cap = h === 1 ? peaks[idx].res : refAmp * SUB_DECAY[h - 1];
      peaks[idx].res = Math.max(0, peaks[idx].res - Math.min(peaks[idx].res, cap));
    }
  }

  return { notes: found, peaks, noiseFloor, peakFloor, maxMag, rms };
}

/**
 * Evaluate whether `samples` matches `targetMidis`.
 * Uses monophonic YIN + spectral check for 1-note targets and iterative harmonic
 * matching pursuit with foreign-voice energy guard for 2-6 note chords.
 */
export function scoreChordMatch(samples, sampleRate, targetMidis, options = {}) {
  const uniqueTargets = [...new Set((targetMidis || []).map((m) => Math.round(m)))];
  if (!uniqueTargets.length) {
    return { matched: false, matchedMidis: [], missingMidis: [], confidence: 0 };
  }

  const rmsGate = options.rmsGate ?? 0.004;
  const octaveLenient = Boolean(options.octaveLenient);
  const rms = computeRms(samples);
  if (rms < rmsGate) {
    return { matched: false, matchedMidis: [], missingMidis: uniqueTargets, confidence: 0 };
  }

  if (uniqueTargets.length === 1) {
    const target = uniqueTargets[0];
    const detected = detectMonophonicPitch(samples, sampleRate, options);
    const maxCents = options.maxCents ?? 45;
    const minClarity = options.minClarity ?? 0.78;
    const pitchOk = detected !== null
      && detected.clarity >= minClarity
      && Math.abs(detected.cents) <= maxCents
      && (detected.midi === target
        || (octaveLenient && (((detected.midi % 12) + 12) % 12) === (((target % 12) + 12) % 12)));

    return {
      matched: pitchOk,
      matchedMidis: pitchOk ? [target] : [],
      missingMidis: pitchOk ? [] : [target],
      confidence: pitchOk ? detected.clarity : 0,
      detectedPitch: detected,
    };
  }

  const minMidi = Math.min(MIN_CHORD_MIDI, ...uniqueTargets);
  const maxMidi = Math.max(MAX_CHORD_MIDI, ...uniqueTargets);
  const { notes, peaks, noiseFloor, peakFloor } = estimatePolyphonicPitches(samples, sampleRate, {
    ...options,
    minMidi,
    maxMidi,
  });

  if (!notes.length) {
    return { matched: false, matchedMidis: [], missingMidis: uniqueTargets, confidence: 0, detectedVoices: [] };
  }

  const topScore = notes[0].score;
  const topH1 = notes[0].h1 || topScore * 0.5;
  const noteSet = new Set(notes.map((n) => n.midi));
  const pcSet = new Set(notes.map((n) => ((n.midi % 12) + 12) % 12));

  const matchedMidis = [];
  const missingMidis = [];
  for (const t of uniqueTargets) {
    const pc = ((t % 12) + 12) % 12;
    if (octaveLenient ? pcSet.has(pc) : noteSet.has(t)) {
      matchedMidis.push(t);
      continue;
    }

    const f0 = midiToFreq(t);
    const i1 = findPeakNear(peaks, f0, 0.025, true);
    const i2 = findPeakNear(peaks, f0 * 2, 0.025, true);
    const i3 = findPeakNear(peaks, f0 * 3, 0.025, true);
    const lowerOct = notes.find((n) => n.midi === t - 12);

    const hasOwnFundamental = i1 >= 0
      && peaks[i1].amp > Math.max(noiseFloor * 4.0, peakFloor, topH1 * 0.04)
      && (i2 >= 0 || peaks[i1].amp > Math.max(noiseFloor * 8.0, topH1 * 0.08));
    const independentOfLowerOct = !lowerOct
      || (i1 >= 0 && peaks[i1].res > Math.max(noiseFloor * 3.5, topH1 * 0.04))
      || (i3 >= 0 && peaks[i3].res > Math.max(noiseFloor * 3.0, topH1 * 0.03));

    if (hasOwnFundamental && independentOfLowerOct) {
      matchedMidis.push(t);
    } else {
      missingMidis.push(t);
    }
  }

  const targetPCs = new Set(uniqueTargets.map((m) => ((m % 12) + 12) % 12));
  const matchedPCs = new Set(matchedMidis.map((m) => ((m % 12) + 12) % 12));
  const strongForeign = notes.filter(
    (n) => !targetPCs.has(((n.midi % 12) + 12) % 12) && (n.score / topScore) >= 0.30
  );

  let targetEnergy = 0;
  let totalEnergy = 0;
  for (const n of notes) {
    totalEnergy += n.score;
    if (targetPCs.has(((n.midi % 12) + 12) % 12)) {
      targetEnergy += n.score;
    }
  }
  const targetRatio = totalEnergy > 0 ? targetEnergy / totalEnergy : 0;

  let countOk = false;
  if (uniqueTargets.length <= 2) {
    countOk = matchedMidis.length === uniqueTargets.length;
  } else if (uniqueTargets.length === 3) {
    countOk = matchedMidis.length === 3 || matchedPCs.size === targetPCs.size;
  } else {
    countOk = matchedMidis.length >= Math.ceil(uniqueTargets.length * 0.75)
      && matchedPCs.size >= Math.ceil(targetPCs.size * 0.75);
  }

  const matched = countOk && strongForeign.length <= 1 && targetRatio >= 0.65;
  return {
    matched,
    matchedMidis,
    missingMidis,
    confidence: Math.min(1, targetRatio),
    detectedVoices: notes.map((n) => n.midi),
  };
}

/**
 * Tracks RMS dips and attack spikes so consecutive identical notes or chords
 * require a genuine new pluck instead of auto-advancing on sustain.
 */
export class OnsetTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.localMinRms = Infinity;
    this.wasSilent = true;
    this.lastOnsetMs = -Infinity;
  }

  update(rms, nowMs, rmsGate = 0.004) {
    if (rms < rmsGate) {
      this.wasSilent = true;
      this.localMinRms = Math.min(this.localMinRms, rms);
      return { isOnset: false, lastOnsetMs: this.lastOnsetMs };
    }

    const isJump = this.wasSilent || rms > Math.max(rmsGate * 1.4, this.localMinRms * 1.38);
    if (isJump && nowMs - this.lastOnsetMs >= 85) {
      this.lastOnsetMs = nowMs;
      this.wasSilent = false;
      this.localMinRms = rms;
      return { isOnset: true, lastOnsetMs: nowMs };
    }

    this.wasSilent = false;
    this.localMinRms = Math.min(this.localMinRms, rms);
    return { isOnset: false, lastOnsetMs: this.lastOnsetMs };
  }

  hasReattackSince(timestampMs) {
    return this.lastOnsetMs > timestampMs;
  }
}

/**
 * Build concise French coaching feedback comparing a detected pitch against target note(s).
 */
export function buildCoachingHint(detectedPitch, targetPositions, options = {}) {
  if (!detectedPitch) {
    return { status: 'idle', text: 'Jouez la note ou l’accord affiché…' };
  }

  const targets = (targetPositions || [])
    .map((p) => (typeof p === 'number' ? p : p?.midi))
    .filter((m) => Number.isFinite(m));
  if (!targets.length) {
    return { status: 'idle', text: 'Aucune cible active.' };
  }

  const uniqueTargets = [...new Set(targets)];
  const detectedMidi = detectedPitch.midi;
  const name = midiToName(detectedMidi);
  const octaveLenient = Boolean(options.octaveLenient);

  let bestTarget = uniqueTargets[0];
  let bestDiff = detectedMidi - bestTarget;

  for (const t of uniqueTargets) {
    let diff = detectedMidi - t;
    if (octaveLenient) {
      let pcDiff = (((detectedMidi - t) % 12) + 12) % 12;
      if (pcDiff > 6) pcDiff -= 12;
      diff = pcDiff;
    }
    if (Math.abs(diff) < Math.abs(bestDiff)) {
      bestTarget = t;
      bestDiff = diff;
    }
  }

  if (bestDiff === 0) {
    const cents = Math.round(detectedPitch.cents || 0);
    if (Math.abs(cents) > 30) {
      const dir = cents > 0 ? 'haut' : 'bas';
      const sign = cents > 0 ? '+' : '';
      return {
        status: 'close',
        text: `Entendu : ${name} — accordage légèrement ${dir} (${sign}${cents} c)`,
      };
    }
    return { status: 'hit', text: `Juste ! (${name})` };
  }

  const absDiff = Math.abs(bestDiff);
  if (absDiff <= 4) {
    const dir = bestDiff > 0 ? 'haut' : 'bas';
    const plural = absDiff > 1 ? 's' : '';
    return {
      status: 'near',
      text: `Entendu : ${name} — ${absDiff} case${plural} trop ${dir}`,
    };
  }

  const targetLabels = uniqueTargets.map((m) => midiToName(m)).join(' + ');
  return {
    status: 'wrong',
    text: `Entendu : ${name} — attendu ${targetLabels}`,
  };
}
