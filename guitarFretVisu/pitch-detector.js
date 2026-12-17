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
function freqToMidiFloat(freq) {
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
 * Compute zero-mean RMS over only the most recent `maxWindow` samples
 * so short high-string attacks aren't diluted by an 8192-sample tail.
 */
export function computeRecentRms(samples, maxWindow = 2048) {
  if (!samples || samples.length === 0) return 0;
  const start = Math.max(0, samples.length - maxWindow);
  return computeRms(samples.subarray(start));
}

/**
 * Measure average peak bin magnitude near each target note's fundamental
 * in the trailing 2048 samples (used to detect re-plucks of a target string
 * even when other chord strings remain loud).
 */
export function measureTargetFundamentalAmp(samples, sampleRate, targetMidis) {
  if (!samples?.length || !sampleRate || !targetMidis?.length) return 0;
  const { magnitudes, fftSize } = computeZeroPaddedSpectrum(samples, 2048, 4096);
  if (!fftSize || !magnitudes.length) return 0;

  const binHz = sampleRate / fftSize;
  const unique = [...new Set(targetMidis.map((m) => Math.round(m)))];
  let sum = 0;
  for (const m of unique) {
    const f0 = midiToFreq(m);
    const bLo = Math.max(1, Math.floor((f0 * 0.97) / binHz));
    const bHi = Math.min(magnitudes.length - 1, Math.ceil((f0 * 1.03) / binHz));
    let best = 0;
    for (let b = bLo; b <= bHi; b++) {
      if (magnitudes[b] > best) best = magnitudes[b];
    }
    sum += best;
  }
  return sum / unique.length;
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
 * Extract strict local spectral peaks with log-magnitude parabolic frequency interpolation.
 */
export function extractSpectralPeaks(samples, sampleRate, winLen = 4096, fftSize = 8192) {
  const { magnitudes, fftSize: actualFft, rms } = computeZeroPaddedSpectrum(samples, winLen, fftSize);
  if (!actualFft || !sampleRate) {
    return { peaks: [], noiseFloor: 1e-6, highNoiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const binHz = sampleRate / actualFft;
  const bMin = Math.max(2, Math.floor(65 / binHz));
  const bMax = Math.min(magnitudes.length - 2, Math.ceil(5500 / binHz));
  if (bMax <= bMin) {
    return { peaks: [], noiseFloor: 1e-6, highNoiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const bandVals = [];
  const highVals = [];
  let maxMag = 0;
  for (let b = bMin; b <= bMax; b++) {
    const v = magnitudes[b];
    bandVals.push(v);
    if (b * binHz >= 500) highVals.push(v);
    if (v > maxMag) maxMag = v;
  }

  const noiseFloor = Math.max(1e-6, medianOf(bandVals));
  const highNoiseFloor = highVals.length >= 8 ? Math.max(1e-6, medianOf(highVals)) : noiseFloor;
  const peakFloor = Math.max(noiseFloor * 3.0, maxMag * 0.010);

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

  return { peaks, noiseFloor, highNoiseFloor, peakFloor, maxMag, rms };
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

function runYinWindow(samples, sampleRate, windowSize, minFreq, maxFreq, yinThreshold, rmsGate) {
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

  // Light 1-pole 55 Hz HPF stabilizes YIN against 50/60 Hz hum & body thump
  const rc = 1 / (2 * Math.PI * 55);
  const dt = 1 / sampleRate;
  const hpAlpha = rc / (rc + dt);
  const yinBuf = new Float32Array(n);
  yinBuf[0] = centered[0];
  for (let i = 1; i < n; i++) {
    yinBuf[i] = hpAlpha * (yinBuf[i - 1] + centered[i] - centered[i - 1]);
  }

  const halfLen = Math.floor(n / 2);
  const tauMin = Math.max(2, Math.floor(sampleRate / maxFreq));
  const tauMax = Math.min(halfLen - 2, Math.ceil(sampleRate / minFreq));
  if (tauMax <= tauMin) return null;

  const diff = new Float64Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    for (let j = 0; j < halfLen; j++) {
      const delta = yinBuf[j] - yinBuf[j + tau];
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

  // Verify YIN fundamental in the spectrum of the exact same window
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
 * Detect a single guitar note using DC-removed & HPF-stabilized YIN + parabolic
 * interpolation, cross-checked against a short-window spectrum and backed by a
 * fast 1024-sample high-note attack fallback (240+ Hz).
 */
export function detectMonophonicPitch(samples, sampleRate, options = {}) {
  if (!samples || !samples.length || !sampleRate) return null;
  const minFreq = options.minFreq ?? 65;
  const maxFreq = options.maxFreq ?? 1600;
  const yinThreshold = options.yinThreshold ?? 0.20;
  const rmsGate = options.rmsGate ?? 0.0035;
  const windowSize = options.windowSize ?? 2048;

  const primary = runYinWindow(samples, sampleRate, windowSize, minFreq, maxFreq, yinThreshold, rmsGate);
  if ((!primary || primary.clarity < 0.78) && windowSize >= 2048 && samples.length >= 1024) {
    const fast = runYinWindow(
      samples,
      sampleRate,
      1024,
      Math.max(minFreq, 280),
      maxFreq,
      yinThreshold,
      rmsGate,
    );
    if (fast && fast.clarity >= 0.84 && (!primary || fast.clarity > primary.clarity + 0.08)) {
      return fast;
    }
  }
  return primary;
}

/**
 * Estimate active polyphonic guitar voices using iterative harmonic matching pursuit
 * on interpolated spectral peaks (`4096 -> 8192` zero-padded FFT).
 */
export function estimatePolyphonicPitches(samples, sampleRate, options = {}) {
  const winLen = options.winLen ?? 4096;
  const fftSize = options.fftSize ?? 8192;
  const rmsGate = options.rmsGate ?? 0.0035;

  if (!samples || !samples.length || !sampleRate) {
    return { notes: [], peaks: [], noiseFloor: 1e-6, highNoiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms: 0 };
  }

  const tail = samples.length > winLen ? samples.subarray(samples.length - winLen) : samples;
  const rms = computeRms(tail);
  if (rms < rmsGate) {
    return { notes: [], peaks: [], noiseFloor: 1e-6, highNoiseFloor: 1e-6, peakFloor: 1e-6, maxMag: 0, rms };
  }

  const { peaks, noiseFloor, highNoiseFloor, peakFloor, maxMag } = extractSpectralPeaks(samples, sampleRate, winLen, fftSize);
  if (!peaks.length) {
    return { notes: [], peaks, noiseFloor, highNoiseFloor, peakFloor, maxMag, rms };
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
      const localNoise = m >= 64 ? Math.min(noiseFloor, highNoiseFloor) : noiseFloor;
      const indices = [];
      let score = 0;
      let active = 0;
      let h1Amp = 0;
      let h1Freq = f0;
      let oddActive = 0;
      let h2Amp = 0;

      for (let h = 1; h <= 6; h++) {
        const hf = f0 * h;
        if (hf > 5400) break;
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

      const valid = (h1Amp > Math.max(localNoise * 4.0, peakFloor) && (active >= 2 || h1Amp > localNoise * 12.0))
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
    if (found.length > 0 && bestScore < found[0].score * 0.05) break;
    const minVoiceScore = bestM >= 64
      ? Math.max(Math.min(noiseFloor, highNoiseFloor) * 8.0, maxMag * 0.025)
      : Math.max(noiseFloor * 6.0, maxMag * 0.03);
    if (bestScore < minVoiceScore) break;

    found.push({ midi: bestM, score: bestScore, h1: bestH1, freq: bestFreq });
    usedMidi.add(bestM);

    const refAmp = Math.max(bestH1, bestScore * 0.45);
    for (const [h, idx] of bestIndices) {
      const cap = h === 1 ? peaks[idx].res : refAmp * SUB_DECAY[h - 1];
      peaks[idx].res = Math.max(0, peaks[idx].res - Math.min(peaks[idx].res, cap));
    }
  }

  return { notes: found, peaks, noiseFloor, highNoiseFloor, peakFloor, maxMag, rms };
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

  const rmsGate = options.rmsGate ?? 0.0035;
  const octaveLenient = Boolean(options.octaveLenient);
  const rms = computeRecentRms(samples, 2048);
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
  const { notes, peaks, noiseFloor, highNoiseFloor, peakFloor } = estimatePolyphonicPitches(samples, sampleRate, {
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
    const localNoise = t >= 64 ? Math.min(noiseFloor, highNoiseFloor) : noiseFloor;
    const tolRatio = t >= 64 ? 0.028 : 0.025;
    const i1 = findPeakNear(peaks, f0, tolRatio, true);
    const i2 = findPeakNear(peaks, f0 * 2, tolRatio, true);
    const i3 = findPeakNear(peaks, f0 * 3, tolRatio, true);
    const lowerOct = notes.find((n) => n.midi === t - 12);

    const h1MinRatio = t >= 64 ? 0.03 : 0.04;
    const h1StrongRatio = t >= 64 ? 0.05 : 0.08;
    const h1WithH2Mult = t >= 64 ? 6.0 : 4.0;
    const h1StrongMult = t >= 64 ? 10.0 : 8.0;
    const hasOwnFundamental = i1 >= 0
      && peaks[i1].amp > Math.max(localNoise * h1WithH2Mult, peakFloor, topH1 * h1MinRatio)
      && (i2 >= 0 || peaks[i1].amp > Math.max(localNoise * h1StrongMult, topH1 * h1StrongRatio));
    const independentOfLowerOct = !lowerOct
      || (i1 >= 0 && peaks[i1].res > Math.max(localNoise * 3.5, topH1 * 0.04))
      || (i3 >= 0 && peaks[i3].res > Math.max(localNoise * 3.0, topH1 * 0.03));

    if (hasOwnFundamental && independentOfLowerOct) {
      matchedMidis.push(t);
    } else {
      missingMidis.push(t);
    }
  }

  const targetPCs = new Set(uniqueTargets.map((m) => ((m % 12) + 12) % 12));
  const matchedPCs = new Set(matchedMidis.map((m) => ((m % 12) + 12) % 12));
  const lingeringKeys = new Set(
    (options.lingeringMidis || []).map((m) =>
      octaveLenient ? (((Math.round(m) % 12) + 12) % 12) : Math.round(m)
    )
  );
  const hasFreshTarget = lingeringKeys.size === 0
    || matchedMidis.some((m) =>
      !lingeringKeys.has(octaveLenient ? (((m % 12) + 12) % 12) : m)
    );

  const isLingeringVoice = (voice) => {
    if (!hasFreshTarget || lingeringKeys.size === 0) return false;
    const key = octaveLenient ? (((voice.midi % 12) + 12) % 12) : voice.midi;
    return lingeringKeys.has(key);
  };

  const strongForeign = notes.filter(
    (n) => !targetPCs.has(((n.midi % 12) + 12) % 12)
      && !isLingeringVoice(n)
      && (n.score / topScore) >= 0.30
  );

  let targetEnergy = 0;
  let totalEnergy = 0;
  for (const n of notes) {
    if (targetPCs.has(((n.midi % 12) + 12) % 12)) {
      totalEnergy += n.score;
      targetEnergy += n.score;
    } else {
      totalEnergy += isLingeringVoice(n) ? n.score * 0.15 : n.score;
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

function localBinProminence(magnitudes, bin) {
  const vals = [];
  for (let d = -18; d <= 18; d++) {
    if (Math.abs(d) <= 3) continue;
    const idx = bin + d;
    if (idx >= 2 && idx < magnitudes.length - 2) {
      vals.push(magnitudes[idx]);
    }
  }
  if (!vals.length) return 1;
  vals.sort((a, b) => a - b);
  const q35 = vals[Math.floor(vals.length * 0.35)] || 1e-6;
  return magnitudes[bin] / Math.max(1e-6, q35);
}

function findProminentSpectrumPeak(magnitudes, binHz, centerHz, tolRatio) {
  const bLo = Math.max(2, Math.floor((centerHz * (1 - tolRatio)) / binHz));
  const bHi = Math.min(magnitudes.length - 3, Math.ceil((centerHz * (1 + tolRatio)) / binHz));
  let best = null;
  for (let b = bLo; b <= bHi; b++) {
    const m0 = magnitudes[b - 1];
    const m1 = magnitudes[b];
    const m2 = magnitudes[b + 1];
    if (m1 >= m0 && m1 >= m2) {
      const prom = localBinProminence(magnitudes, b);
      if (!best || m1 > best.amp) {
        const l0 = Math.log(m0 + 1e-12);
        const l1 = Math.log(m1 + 1e-12);
        const l2 = Math.log(m2 + 1e-12);
        const denom = l0 - 2 * l1 + l2;
        const shift = Math.abs(denom) > 1e-12
          ? Math.max(-0.5, Math.min(0.5, (0.5 * (l0 - l2)) / denom))
          : 0;
        best = {
          freq: (b + shift) * binHz,
          amp: m1,
          prom,
        };
      }
    }
  }
  return best;
}

/**
 * Targeted harmonic-locked tonal detector for playing cleanly over sustaining
 * previous notes or chords (even when string beating causes monophonic YIN to
 * fail or mis-track). Rejects broadband noise, rumble, and resonant scrapes via
 * 35th-percentile local flanking prominence + locked 2nd-harmonic check +
 * sub-harmonic alias guard.
 */
export function detectTargetNoteOverRing(samples, sampleRate, targetMidis, options = {}) {
  const uniqueTargets = [...new Set((targetMidis || []).map((m) => Math.round(m)))];
  if (!uniqueTargets.length || !samples?.length || !sampleRate) return null;

  const rmsGate = options.rmsGate ?? 0.0035;
  const rms = computeRecentRms(samples, 2048);
  if (rms < rmsGate) return null;

  const spec4k = computeZeroPaddedSpectrum(samples, 4096, 8192);
  const spec2k = computeZeroPaddedSpectrum(samples, 2048, 4096);
  if (!spec4k.fftSize || !spec2k.fftSize) return null;

  const mags4k = spec4k.magnitudes;
  const binHz4k = sampleRate / spec4k.fftSize;
  const mags2k = spec2k.magnitudes;
  const binHz2k = sampleRate / spec2k.fftSize;

  let totalSpecSq4k = 0;
  const maxSpecBin4k = Math.min(mags4k.length, Math.ceil(5000 / binHz4k));
  for (let b = 4; b < maxSpecBin4k; b++) {
    totalSpecSq4k += mags4k[b] * mags4k[b];
  }
  const specRms4k = Math.sqrt(totalSpecSq4k);
  if (specRms4k <= 1e-6) return null;

  let totalSpecSq2k = 0;
  const maxSpecBin2k = Math.min(mags2k.length, Math.ceil(5000 / binHz2k));
  for (let b = 2; b < maxSpecBin2k; b++) {
    totalSpecSq2k += mags2k[b] * mags2k[b];
  }
  const specRms2k = Math.sqrt(totalSpecSq2k);

  const octaveLenient = Boolean(options.octaveLenient);
  let candidates = uniqueTargets;
  if (octaveLenient) {
    const targetPCs = new Set(uniqueTargets.map((m) => ((m % 12) + 12) % 12));
    candidates = [];
    for (let m = MIN_CHORD_MIDI; m <= MAX_CHORD_MIDI; m++) {
      if (targetPCs.has(((m % 12) + 12) % 12)) candidates.push(m);
    }
  }

  const lingeringSet = new Set((options.lingeringMidis || []).map((m) => Math.round(m)));
  const lingeringPCs = new Set([...lingeringSet].map((m) => ((m % 12) + 12) % 12));
  const yinPitch = options.detectedPitch || null;
  const targetKeys = new Set(
    uniqueTargets.map((m) => (octaveLenient ? (((m % 12) + 12) % 12) : m))
  );

  let freshWrongPeak4k = null;
  let freshWrongPeak2k = null;
  if (yinPitch && yinPitch.clarity >= 0.82) {
    const yinKey = octaveLenient ? (((yinPitch.midi % 12) + 12) % 12) : yinPitch.midi;
    const isTarget = targetKeys.has(yinKey);
    const isLingering = octaveLenient
      ? lingeringPCs.has(yinKey)
      : lingeringSet.has(yinPitch.midi);
    if (!isTarget && !isLingering) {
      freshWrongPeak4k = findProminentSpectrumPeak(mags4k, binHz4k, yinPitch.frequency, 0.03);
      freshWrongPeak2k = findProminentSpectrumPeak(mags2k, binHz2k, yinPitch.frequency, 0.04);
    }
  }

  let bestMatch = null;
  let bestAmp = 0;

  for (const candMidi of candidates) {
    const f0 = midiToFreq(candMidi);
    const p1_4k = findProminentSpectrumPeak(mags4k, binHz4k, f0, 0.026);
    const p1_2k = findProminentSpectrumPeak(mags2k, binHz2k, f0, 0.032);

    // Check high-resolution 4k spectrum first (note spanning buffer + ringing chord bleed)
    let pass4k = Boolean(p1_4k && p1_4k.prom >= 9.5 && p1_4k.amp >= specRms4k * 0.035);
    if (pass4k) {
      if (!p1_2k || p1_2k.prom < 2.2 || p1_2k.amp < p1_4k.amp * 0.35) {
        pass4k = false;
      } else {
        const p2_4k = findProminentSpectrumPeak(mags4k, binHz4k, p1_4k.freq * 2, 0.012);
        const hasH2_4k = p2_4k && p2_4k.prom >= 6.5 && p2_4k.amp >= p1_4k.amp * 0.05;
        if (!hasH2_4k && !(candMidi >= 72 && p1_4k.prom >= 18.0 && p1_4k.amp >= specRms4k * 0.12)) {
          pass4k = false;
        }
      }
    }

    // Fallback to recent 2k window for fresh high-note attacks inside the last 46 ms
    let use2k = false;
    if (!pass4k && candMidi >= 64 && p1_2k && p1_2k.prom >= 14.0 && specRms2k > 1e-6 && p1_2k.amp >= specRms2k * 0.035) {
      const p2_2k = findProminentSpectrumPeak(mags2k, binHz2k, p1_2k.freq * 2, 0.018);
      const hasH2_2k = p2_2k && p2_2k.prom >= 8.0 && p2_2k.amp >= p1_2k.amp * 0.05;
      if (hasH2_2k || (candMidi >= 72 && p1_2k.prom >= 24.0 && p1_2k.amp >= specRms2k * 0.12)) {
        use2k = true;
      }
    }

    if (!pass4k && !use2k) continue;

    const p1 = use2k ? p1_2k : p1_4k;
    const freshWrongPeak = use2k ? freshWrongPeak2k : freshWrongPeak4k;
    if (freshWrongPeak && !lingeringSet.has(candMidi) && p1.amp < freshWrongPeak.amp * 0.28) {
      continue;
    }

    // Sub-harmonic alias guard (reject harmonics of louder lower notes)
    let isAlias = false;
    for (const [k, ratioCap] of [[2, 0.92], [3, 0.72], [4, 0.55], [5, 0.40]]) {
      const fSub = p1.freq / k;
      if (fSub < 65) continue;
      const sub1 = findProminentSpectrumPeak(mags4k, binHz4k, fSub, 0.03);
      const sub2 = k !== 2 ? findProminentSpectrumPeak(mags4k, binHz4k, fSub * 2, 0.02) : null;
      const sub3 = k !== 3 ? findProminentSpectrumPeak(mags4k, binHz4k, fSub * 3, 0.02) : null;
      const sub5 = k === 2 ? findProminentSpectrumPeak(mags4k, binHz4k, fSub * 5, 0.02) : null;

      const sub1Active = Boolean(
        sub1 && sub1.prom >= 6.0 && (k !== 2 || !sub3 || sub1.amp >= sub3.amp * 0.5)
      );
      const rolledBassActive = !sub1Active && fSub < 125
        && Boolean(sub3 && sub3.prom >= 6.0)
        && Boolean(
          (sub1 && sub1.prom >= 2.5)
          || (sub5 && sub5.prom >= 4.0)
          || (sub2 && sub2.prom >= 6.0)
        );
      if (sub1Active || rolledBassActive) {
        const refSubAmp = sub1Active
          ? Math.max(sub1.amp, sub2 && sub2.prom >= 6.0 ? sub2.amp : 0)
          : Math.max(
              sub2 && sub2.prom >= 6.0 ? sub2.amp : 0,
              sub3 && sub3.prom >= 6.0 ? sub3.amp * 1.55 : 0,
            );
        if (p1.amp < refSubAmp * ratioCap) {
          isAlias = true;
          break;
        }
      }
    }
    if (isAlias) continue;

    const midiFloat = freqToMidiFloat(p1.freq);
    const rounded = Math.round(midiFloat);
    const cents = Math.round((midiFloat - rounded) * 100);
    if (rounded !== candMidi || Math.abs(cents) > 45) continue;

    if (!bestMatch || p1.amp > bestAmp) {
      bestAmp = p1.amp;
      bestMatch = {
        frequency: p1.freq,
        midiFloat,
        midi: rounded,
        cents,
        clarity: 0.85,
        rms,
        fromPolyFallback: true,
      };
    }
  }

  return bestMatch;
}

/**
 * Tracks RMS dips, 512-sample sub-window jumps, and high-frequency pick transient
 * flux so consecutive identical notes/chords detect genuine re-plucks even over
 * sustaining strings without requiring a mute to silence.
 */
export class OnsetTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.localMinRms = Infinity;
    this.localMinHfRms = Infinity;
    this.wasSilent = true;
    this.lastOnsetMs = -Infinity;
  }

  update(rms, nowMs, rmsGate = 0.0035, samples = null) {
    let hfRms = null;
    let effectiveRms = rms;
    if (samples && samples.length >= 1024) {
      const len = samples.length;
      const b0 = computeRms(samples.subarray(len - 1024, len - 512));
      const b1 = computeRms(samples.subarray(len - 512));
      this.localMinRms = Math.min(this.localMinRms, b0);
      effectiveRms = Math.max(rms, b1);

      let hfSumSq = 0;
      const hfStart = len - 511;
      for (let i = hfStart; i < len; i++) {
        const d = samples[i] - samples[i - 1];
        hfSumSq += d * d;
      }
      hfRms = Math.sqrt(hfSumSq / 511);
    }

    if (effectiveRms < rmsGate) {
      this.wasSilent = true;
      this.localMinRms = Math.min(this.localMinRms, effectiveRms);
      if (hfRms !== null) this.localMinHfRms = Math.min(this.localMinHfRms, hfRms);
      return { isOnset: false, lastOnsetMs: this.lastOnsetMs };
    }

    const rmsJump = this.wasSilent || effectiveRms > Math.max(rmsGate * 1.4, this.localMinRms * 1.24);
    const hfJump = hfRms !== null
      && hfRms >= rmsGate * 0.45
      && hfRms > this.localMinHfRms * 1.48;

    if ((rmsJump || hfJump) && nowMs - this.lastOnsetMs >= 85) {
      this.lastOnsetMs = nowMs;
      this.wasSilent = false;
      this.localMinRms = effectiveRms;
      this.localMinHfRms = hfRms ?? Infinity;
      return { isOnset: true, lastOnsetMs: nowMs };
    }

    this.wasSilent = false;
    this.localMinRms = Math.min(this.localMinRms, effectiveRms);
    if (hfRms !== null) {
      this.localMinHfRms = Math.min(this.localMinHfRms, hfRms);
    }
    return { isOnset: false, lastOnsetMs: this.lastOnsetMs };
  }

  hasReattackSince(timestampMs) {
    return this.lastOnsetMs > timestampMs;
  }
}

/**
 * Build concise English coaching feedback comparing a detected pitch against target note(s).
 */
export function buildCoachingHint(detectedPitch, targetPositions, options = {}) {
  if (!detectedPitch) {
    return { status: 'idle', text: 'Play the displayed note or chord…' };
  }

  const targets = (targetPositions || [])
    .map((p) => (typeof p === 'number' ? p : p?.midi))
    .filter((m) => Number.isFinite(m));
  if (!targets.length) {
    return { status: 'idle', text: 'No active target.' };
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
      const dir = cents > 0 ? 'sharp' : 'flat';
      const sign = cents > 0 ? '+' : '';
      return {
        status: 'close',
        text: `Heard: ${name} — slightly ${dir} (${sign}${cents} c)`,
      };
    }
    return { status: 'hit', text: `Spot on! (${name})` };
  }

  const absDiff = Math.abs(bestDiff);
  if (absDiff <= 4) {
    const dir = bestDiff > 0 ? 'high' : 'low';
    const plural = absDiff > 1 ? 's' : '';
    return {
      status: 'near',
      text: `Heard: ${name} — ${absDiff} fret${plural} too ${dir}`,
    };
  }

  const targetLabels = uniqueTargets.map((m) => midiToName(m)).join(' + ');
  return {
    status: 'wrong',
    text: `Heard: ${name} — expected ${targetLabels}`,
  };
}
