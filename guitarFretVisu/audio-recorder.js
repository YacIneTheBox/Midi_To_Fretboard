/**
 * Lossless Web Audio mono WAV guitar recorder, silence trimmer, and localStorage take store.
 * Pure DSP helpers and RecordingStore have zero DOM dependencies so they run in Node tests.
 */

const RECORDINGS_STORAGE_KEY = 'fretboardRecordings:v1';
const MONITOR_FFT_SIZE = 8192;

const WORKLET_PROCESSOR_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs && inputs[0];
    if (input && input[0] && input[0].length) {
      this.port.postMessage(input[0].slice());
    }
    return true;
  }
}
registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
`;

function safeDefaultStorage() {
  try {
    return typeof globalThis !== 'undefined' && globalThis.localStorage
      ? globalThis.localStorage
      : null;
  } catch {
    return null;
  }
}

export function concatFloat32Chunks(chunks) {
  if (!Array.isArray(chunks) || !chunks.length) {
    return new Float32Array(0);
  }
  let totalLen = 0;
  for (const chunk of chunks) {
    if (chunk && chunk.length) totalLen += chunk.length;
  }
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of chunks) {
    if (!chunk || !chunk.length) continue;
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

export function computePeakAndRms(samples) {
  if (!samples || !samples.length) {
    return { rms: 0, peak: 0 };
  }
  const n = samples.length;
  let sum = 0;
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    sum += v;
    const abs = v < 0 ? -v : v;
    if (abs > peak) peak = abs;
  }
  const mean = sum / n;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const centered = samples[i] - mean;
    sumSq += centered * centered;
  }
  return { rms: Math.sqrt(sumSq / n), peak };
}

export function trimLeadingTrailingSilence(samples, sampleRate, options = {}) {
  const {
    rmsThreshold = 0.003,
    windowMs = 30,
    prePadMs = 80,
    postPadMs = 180,
  } = options;

  if (!samples || !samples.length || !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return { samples: new Float32Array(0), isSilent: true, durationSec: 0, trimmedStartSec: 0 };
  }

  const n = samples.length;
  let globalSum = 0;
  for (let i = 0; i < n; i++) globalSum += samples[i];
  const mean = globalSum / n;

  const winSamples = Math.max(1, Math.round(sampleRate * (windowMs / 1000)));
  const hopSamples = Math.max(1, Math.floor(winSamples / 2));

  let firstActiveStart = -1;
  let lastActiveEnd = -1;

  for (let start = 0; start < n; start += hopSamples) {
    const end = Math.min(n, start + winSamples);
    const len = end - start;
    if (len <= 0) break;
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const centered = samples[i] - mean;
      sumSq += centered * centered;
    }
    const winRms = Math.sqrt(sumSq / len);
    if (winRms >= rmsThreshold) {
      if (firstActiveStart === -1) firstActiveStart = start;
      lastActiveEnd = end;
    }
    if (end >= n) break;
  }

  if (firstActiveStart === -1) {
    return { samples: new Float32Array(0), isSilent: true, durationSec: 0, trimmedStartSec: 0 };
  }

  const prePadSamples = Math.round(sampleRate * (prePadMs / 1000));
  const postPadSamples = Math.round(sampleRate * (postPadMs / 1000));
  const startIdx = Math.max(0, firstActiveStart - prePadSamples);
  const endIdx = Math.min(n, lastActiveEnd + postPadSamples);
  const sliced = samples.slice(startIdx, endIdx);

  return {
    samples: sliced,
    isSilent: false,
    durationSec: sliced.length / sampleRate,
    trimmedStartSec: startIdx / sampleRate,
  };
}

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

export function encodeWav16Mono(samples, sampleRate) {
  const safeRate = Math.max(8000, Math.round(Number(sampleRate) || 44100));
  const len = samples ? samples.length : 0;
  const dataBytes = len * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);           // PCM chunk size
  view.setUint16(20, 1, true);            // AudioFormat = PCM
  view.setUint16(22, 1, true);            // Mono
  view.setUint32(24, safeRate, true);     // SampleRate
  view.setUint32(28, safeRate * 2, true); // ByteRate
  view.setUint16(32, 2, true);            // BlockAlign
  view.setUint16(34, 16, true);           // BitsPerSample
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    const pcm = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    view.setInt16(offset, pcm, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function compactPayload(payload) {
  if (!payload || typeof payload !== 'object') return payload;
  const slim = { ...payload };
  delete slim.musicxml;
  delete slim.modes_slices;
  return slim;
}

export class RecordingStore {
  constructor(storage = safeDefaultStorage(), maxItems = 8) {
    this.storage = storage;
    this.maxItems = Math.max(1, Number(maxItems) || 8);
  }

  _readRaw() {
    if (!this.storage) return [];
    try {
      const raw = typeof this.storage.getItem === 'function'
        ? this.storage.getItem(RECORDINGS_STORAGE_KEY)
        : this.storage.get?.(RECORDINGS_STORAGE_KEY);
      if (!raw) return [];
      const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  _writeRaw(entries) {
    if (!this.storage) return false;
    const writeValue = (list) => {
      const serialized = JSON.stringify(list);
      if (typeof this.storage.setItem === 'function') {
        this.storage.setItem(RECORDINGS_STORAGE_KEY, serialized);
      } else if (typeof this.storage.set === 'function') {
        this.storage.set(RECORDINGS_STORAGE_KEY, serialized);
      }
    };

    try {
      writeValue(entries);
      return true;
    } catch {
      // QuotaExceededError fallback: strip regenerable musicxml/modes_slices and trim oldest entries
      let slimmed = entries.map((entry) => ({
        ...entry,
        payload: compactPayload(entry.payload),
      }));
      while (slimmed.length > 0) {
        try {
          writeValue(slimmed);
          return true;
        } catch {
          slimmed = slimmed.slice(0, slimmed.length - 1);
        }
      }
      return false;
    }
  }

  list() {
    return this._readRaw().filter(
      (item) => item && typeof item.id === 'string' && item.payload && Array.isArray(item.payload.sequence),
    );
  }

  save({ id = null, title, durationSec = 0, payload }) {
    if (!payload || !Array.isArray(payload.sequence)) return null;
    const entryId = id || `rec-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
    const entry = {
      id: entryId,
      title: String(title || payload.project || 'Enregistrement').trim() || 'Enregistrement',
      createdAt: new Date().toISOString(),
      durationSec: Math.round(Number(durationSec || 0) * 10) / 10,
      numSteps: payload.sequence.length,
      payload,
    };
    const existing = this.list().filter((item) => item.id !== entryId);
    const next = [entry, ...existing].slice(0, this.maxItems);
    this._writeRaw(next);
    return entry;
  }

  remove(id) {
    const next = this.list().filter((item) => item.id !== id);
    this._writeRaw(next);
    return next;
  }
}

function translateMicError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Autorisation micro refusée. Autorisez le microphone dans le navigateur pour enregistrer votre guitare.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Aucun microphone détecté. Branchez une interface audio ou un micro.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Microphone déjà utilisé par une autre application. Fermez-la avant de réessayer.';
  }
  return `Impossible d'activer le microphone (${err?.message || 'erreur inconnue'}).`;
}

export class GuitarAudioRecorder {
  constructor() {
    this.audioCtx = null;
    this.stream = null;
    this.source = null;
    this.analyser = null;
    this.silentGain = null;
    this.captureNode = null;
    this.workletUrl = null;
    this.monitorBuffer = new Float32Array(MONITOR_FFT_SIZE);

    this.armed = false;
    this.recording = false;
    this.countingIn = false;
    this.deviceId = '';
    this.deviceLabel = '';
    this.chunks = [];
    this.sessionToken = 0;
    this.countInTimerId = null;
    this.maxDurationTimerId = null;
    this.recordingStartMs = 0;
  }

  isArmed() { return this.armed; }
  isRecording() { return this.recording; }
  isCountingIn() { return this.countingIn; }

  getElapsedSec(nowMs = performance.now()) {
    if (!this.recording || !this.recordingStartMs) return 0;
    return Math.max(0, (nowMs - this.recordingStartMs) / 1000);
  }

  getActiveDeviceInfo() {
    const track = this.stream?.getAudioTracks?.()[0] || null;
    return {
      deviceId: this.deviceId,
      label: this.deviceLabel,
      trackMuted: Boolean(track?.muted),
    };
  }

  async listDevices() {
    if (!navigator?.mediaDevices?.enumerateDevices) return [];
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices
        .filter((d) => d.kind === 'audioinput')
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Entrée micro ${idx + 1}`,
        }));
    } catch {
      return [];
    }
  }

  async arm(deviceId = null) {
    if (this.armed) {
      this.disarm();
    }

    if (!navigator?.mediaDevices?.getUserMedia) {
      throw new Error(
        'Enregistrement micro indisponible. Ouvrez l’application via http://localhost:8000/index.html.',
      );
    }

    const baseConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    };

    let stream;
    try {
      const audioConstraints = deviceId
        ? { ...baseConstraints, deviceId: { exact: deviceId } }
        : baseConstraints;
      stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    } catch (err) {
      if (deviceId && err?.name === 'OverconstrainedError') {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: baseConstraints });
        } catch (fallbackErr) {
          throw new Error(translateMicError(fallbackErr));
        }
      } else {
        throw new Error(translateMicError(err));
      }
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!this.audioCtx) {
      this.audioCtx = new AudioCtx();
    }
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }

    const track = stream.getAudioTracks()[0];
    this.deviceId = track?.getSettings?.().deviceId || deviceId || '';
    this.deviceLabel = track?.label || '';

    this.stream = stream;
    this.source = this.audioCtx.createMediaStreamSource(stream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = MONITOR_FFT_SIZE;
    this.analyser.smoothingTimeConstant = 0;

    this.silentGain = this.audioCtx.createGain();
    this.silentGain.gain.value = 0;

    this.source.connect(this.analyser);
    this.analyser.connect(this.silentGain);
    this.silentGain.connect(this.audioCtx.destination);
    this.armed = true;
  }

  readMonitorFrame() {
    if (!this.armed || !this.analyser || !this.audioCtx) return null;
    this.analyser.getFloatTimeDomainData(this.monitorBuffer);
    const { rms, peak } = computePeakAndRms(this.monitorBuffer);
    return {
      samples: this.monitorBuffer,
      rms,
      peak,
      sampleRate: this.audioCtx.sampleRate,
    };
  }

  playCountInClick(accent = false) {
    if (!this.audioCtx) return;
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume().catch(() => {});
    }
    const now = this.audioCtx.currentTime;
    const osc = this.audioCtx.createOscillator();
    const gain = this.audioCtx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(accent ? 1046 : 820, now);
    gain.gain.setValueAtTime(0.22, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.035);
    osc.connect(gain);
    gain.connect(this.audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.045);
  }

  async _beginPcmCapture({ maxDurationSec = 300, onAutoStop } = {}) {
    if (!this.armed || !this.audioCtx || !this.source || !this.silentGain) {
      throw new Error('Microphone non initialisé.');
    }
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }

    this.chunks = [];
    this._teardownCaptureNode();

    if (this.audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
      try {
        if (!this.workletUrl) {
          const blob = new Blob([WORKLET_PROCESSOR_CODE], { type: 'application/javascript' });
          this.workletUrl = URL.createObjectURL(blob);
          await this.audioCtx.audioWorklet.addModule(this.workletUrl);
        }
        const workletNode = new AudioWorkletNode(this.audioCtx, 'pcm-capture-processor', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        workletNode.port.onmessage = (evt) => {
          if (this.recording && evt.data && evt.data.length) {
            this.chunks.push(evt.data);
          }
        };
        this.source.connect(workletNode);
        workletNode.connect(this.silentGain);
        this.captureNode = workletNode;
      } catch {
        this._attachScriptProcessorFallback();
      }
    } else {
      this._attachScriptProcessorFallback();
    }

    this.recording = true;
    this.countingIn = false;
    this.recordingStartMs = performance.now();

    if (maxDurationSec > 0) {
      this.maxDurationTimerId = setTimeout(() => {
        if (this.recording) onAutoStop?.();
      }, maxDurationSec * 1000);
    }
  }

  _attachScriptProcessorFallback() {
    const proc = this.audioCtx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (evt) => {
      if (!this.recording) return;
      const ch0 = evt.inputBuffer.getChannelData(0);
      if (ch0 && ch0.length) {
        this.chunks.push(new Float32Array(ch0));
      }
    };
    this.source.connect(proc);
    proc.connect(this.silentGain);
    this.captureNode = proc;
  }

  _teardownCaptureNode() {
    if (this.maxDurationTimerId) {
      clearTimeout(this.maxDurationTimerId);
      this.maxDurationTimerId = null;
    }
    if (this.captureNode) {
      try {
        if (this.captureNode.port) this.captureNode.port.onmessage = null;
        this.captureNode.onaudioprocess = null;
        this.captureNode.disconnect();
      } catch { /* noop */ }
      this.captureNode = null;
    }
  }

  async startRecording({
    countIn = true,
    bpm = 90,
    maxDurationSec = 300,
    onStateChange = null,
    onAutoStop = null,
  } = {}) {
    if (!this.armed) {
      throw new Error('Activez le microphone avant de démarrer.');
    }
    if (this.recording || this.countingIn) return;

    const token = ++this.sessionToken;
    const clampedBpm = Math.max(30, Math.min(240, Number(bpm) || 90));
    const beatMs = Math.round(60000 / clampedBpm);

    if (!countIn) {
      await this._beginPcmCapture({ maxDurationSec, onAutoStop });
      onStateChange?.({ phase: 'recording', bpm: clampedBpm });
      return;
    }

    this.countingIn = true;
    let remainingBeats = 3;

    const stepBeat = async () => {
      if (token !== this.sessionToken || !this.armed || !this.countingIn) return;
      if (remainingBeats > 0) {
        this.playCountInClick(remainingBeats === 3);
        onStateChange?.({ phase: 'countIn', beat: remainingBeats, bpm: clampedBpm });
        remainingBeats--;
        const waitMs = remainingBeats === 0 ? Math.max(beatMs, 90) : beatMs;
        this.countInTimerId = setTimeout(stepBeat, waitMs);
        return;
      }
      // Silence on beat 4 (GO): wait ensures beat 1 click fully decayed before capture begins
      this.countInTimerId = null;
      await this._beginPcmCapture({ maxDurationSec, onAutoStop });
      if (token !== this.sessionToken) return;
      onStateChange?.({ phase: 'recording', bpm: clampedBpm });
    };

    stepBeat();
  }

  stopRecording() {
    this.sessionToken++;
    if (this.countInTimerId) {
      clearTimeout(this.countInTimerId);
      this.countInTimerId = null;
    }
    this.countingIn = false;

    if (!this.recording) {
      this._teardownCaptureNode();
      return {
        isSilent: true,
        wavBytes: new Uint8Array(0),
        sampleRate: this.audioCtx?.sampleRate || 44100,
        durationSec: 0,
        rawDurationSec: 0,
      };
    }

    this.recording = false;
    this._teardownCaptureNode();

    const sampleRate = this.audioCtx?.sampleRate || 44100;
    const merged = concatFloat32Chunks(this.chunks);
    this.chunks = [];
    const rawDurationSec = merged.length / sampleRate;
    const trimmed = trimLeadingTrailingSilence(merged, sampleRate);
    if (trimmed.isSilent || !trimmed.samples.length) {
      return {
        isSilent: true,
        wavBytes: new Uint8Array(0),
        sampleRate,
        durationSec: 0,
        rawDurationSec,
      };
    }

    const wavBytes = encodeWav16Mono(trimmed.samples, sampleRate);
    return {
      isSilent: false,
      wavBytes,
      sampleRate,
      durationSec: trimmed.durationSec,
      rawDurationSec,
    };
  }

  cancelRecording() {
    this.sessionToken++;
    if (this.countInTimerId) {
      clearTimeout(this.countInTimerId);
      this.countInTimerId = null;
    }
    this.countingIn = false;
    this.recording = false;
    this._teardownCaptureNode();
    this.chunks = [];
  }

  disarm() {
    this.cancelRecording();
    this.armed = false;
    if (this.source) {
      try { this.source.disconnect(); } catch { /* noop */ }
      this.source = null;
    }
    if (this.analyser) {
      try { this.analyser.disconnect(); } catch { /* noop */ }
      this.analyser = null;
    }
    if (this.silentGain) {
      try { this.silentGain.disconnect(); } catch { /* noop */ }
      this.silentGain = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try { track.stop(); } catch { /* noop */ }
      }
      this.stream = null;
    }
  }
}
