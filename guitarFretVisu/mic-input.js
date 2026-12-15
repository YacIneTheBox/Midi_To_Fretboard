/**
 * Web Audio microphone capture wrapper for live guitar practice.
 * Disables voice-call DSP (echoCancellation / noiseSuppression / autoGainControl)
 * and routes through a zero-gain sink so Chromium/Linux audio threads continuously
 * pull live PCM frames without outputting speaker sound.
 */

const FFT_SIZE = 8192;

function translateMicError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Autorisation micro refusée. Autorisez le microphone dans le navigateur ou cliquez directement sur le manche pour jouer.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Aucun microphone détecté. Branchez une interface audio ou cliquez directement sur le manche pour jouer.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Microphone déjà utilisé par une autre application. Fermez-la ou cliquez sur le manche pour jouer.';
  }
  return `Impossible d'activer le microphone (${err?.message || 'erreur inconnue'}). Vous pouvez cliquer sur le manche pour jouer.`;
}

export class MicInput {
  constructor() {
    this.audioCtx = null;
    this.stream = null;
    this.source = null;
    this.analyser = null;
    this.silentGain = null;
    this.buffer = new Float32Array(FFT_SIZE);
    this.active = false;
    this.suppressUntilMs = 0;
    this.deviceId = '';
    this.deviceLabel = '';
  }

  isActive() {
    return this.active;
  }

  isSuppressed(nowMs = performance.now()) {
    return nowMs < this.suppressUntilMs;
  }

  suppressFor(durationMs) {
    const now = performance.now();
    this.suppressUntilMs = Math.max(this.suppressUntilMs, now + Math.max(0, durationMs));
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

  getActiveDeviceInfo() {
    const track = this.stream?.getAudioTracks?.()[0] || null;
    return {
      deviceId: this.deviceId,
      label: this.deviceLabel,
      trackMuted: Boolean(track?.muted),
    };
  }

  async start(deviceId = null) {
    if (this.active) {
      this.stop();
    }

    if (!navigator?.mediaDevices?.getUserMedia) {
      throw new Error(
        'Micro indisponible dans ce contexte. Ouvrez l’application via http://localhost:8000/index.html.'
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
    this.analyser.fftSize = FFT_SIZE;
    this.analyser.smoothingTimeConstant = 0;

    // Zero-gain sink keeps Web Audio pulling mic buffers on all browsers/Linux backends.
    this.silentGain = this.audioCtx.createGain();
    this.silentGain.gain.value = 0;

    this.source.connect(this.analyser);
    this.analyser.connect(this.silentGain);
    this.silentGain.connect(this.audioCtx.destination);

    this.active = true;
    this.suppressUntilMs = 0;
  }

  stop() {
    this.active = false;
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

  readFrame() {
    if (!this.active || !this.analyser || !this.audioCtx) return null;
    this.analyser.getFloatTimeDomainData(this.buffer);
    return {
      samples: this.buffer,
      sampleRate: this.audioCtx.sampleRate,
      suppressed: this.isSuppressed(),
    };
  }
}
