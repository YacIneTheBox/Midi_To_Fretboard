/**
 * Horizontal 6-string Guitar Hero highway canvas renderer.
 * Lanes run top-to-bottom e -> B -> G -> D -> A -> E (guitar_string 1..6),
 * directly matching the fretboard and tablature layout below.
 */

const NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

function shortNoteName(midi) {
  const n = NOTES[((midi % 12) + 12) % 12];
  const oct = Math.floor(midi / 12) - 1;
  return `${n}${oct}`;
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

export class HighwayView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.width = 900;
    this.height = 220;
    this.dpr = 1;

    this._stepsRef = null;
    this._timelinePos = [];
    this._visualAnchorPos = 0;
    this._effects = [];
    this._beamFlash = null;
    this._reducedMotion = typeof window !== 'undefined'
      && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    this._resizeObserver = null;
    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(canvas);
    }
    this.resize();
  }

  destroy() {
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
  }

  resize() {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width || this.canvas.clientWidth || 900));
    const h = Math.max(176, Math.round(rect.height || this.canvas.clientHeight || 220));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.width = w;
    this.height = h;
    this.dpr = dpr;
  }

  _ensureTimeline(steps) {
    if (this._stepsRef === steps && this._timelinePos.length === steps.length) return;
    this._stepsRef = steps;
    const pos = new Float64Array(steps.length);
    for (let i = 1; i < steps.length; i++) {
      const rawDt = (steps[i].time_sec ?? i * 0.6) - (steps[i - 1].time_sec ?? (i - 1) * 0.6);
      const clampedDt = Math.min(1.4, Math.max(0.38, rawDt));
      pos[i] = pos[i - 1] + clampedDt * 155;
    }
    this._timelinePos = pos;
    this._visualAnchorPos = pos[0] || 0;
  }

  snapToStep(stepIdx) {
    if (!this._timelinePos.length) return;
    const clamped = Math.max(0, Math.min(this._timelinePos.length - 1, stepIdx));
    this._visualAnchorPos = this._timelinePos[clamped] || 0;
  }

  triggerFeedback({ kind = 'hit', label = '✓', positions = [] }, nowMs = performance.now()) {
    const colorMap = {
      hit: '#3fb984',
      perfect: '#3fb984',
      good: '#e8a33a',
      miss: '#e05d6f',
      skip: '#737d8c',
    };
    const color = colorMap[kind] || '#3fb984';
    this._beamFlash = { color, startMs: nowMs, durationMs: 320 };
    this._effects.push({
      kind,
      label,
      color,
      strings: positions.map((p) => p.guitar_string),
      startMs: nowMs,
      durationMs: this._reducedMotion ? 240 : 540,
    });
  }

  render(state, nowMs = performance.now()) {
    if (!this.ctx) return;
    this.resize();

    const ctx = this.ctx;
    const { width, height, dpr } = this;
    ctx.save();
    ctx.scale(dpr, dpr);

    // Background stage
    const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
    bgGrad.addColorStop(0, '#121417');
    bgGrad.addColorStop(0.5, '#171a1f');
    bgGrad.addColorStop(1, '#121417');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    const gutterW = 48;
    const topPad = 24;
    const bottomPad = 18;
    const laneSpan = (height - topPad - bottomPad) / 5;
    const laneY = (gStr) => topPad + (gStr - 1) * laneSpan;
    const strikeX = Math.max(gutterW + 64, Math.round(width * 0.17));

    // Left string-label gutter
    ctx.fillStyle = 'rgba(17, 19, 22, 0.9)';
    ctx.fillRect(0, 0, gutterW, height);
    ctx.strokeStyle = '#2a2f37';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gutterW, 0);
    ctx.lineTo(gutterW, height);
    ctx.stroke();

    const tuning = state.tuning || [40, 45, 50, 55, 59, 64];
    const stringWidths = [1.0, 1.3, 1.6, 1.9, 2.2, 2.5];

    for (let gStr = 1; gStr <= 6; gStr++) {
      const y = laneY(gStr);
      // String line across highway (1-3 plain steel, 4-6 wound bronze/nickel)
      ctx.strokeStyle = gStr <= 3
        ? 'rgba(214, 220, 230, 0.26)'
        : 'rgba(204, 186, 162, 0.30)';
      ctx.lineWidth = stringWidths[gStr - 1];
      ctx.beginPath();
      ctx.moveTo(gutterW, y);
      ctx.lineTo(width, y);
      ctx.stroke();

      // Tuning name in gutter
      const midi = tuning[6 - gStr];
      ctx.fillStyle = '#a3acb9';
      ctx.font = '700 11px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(shortNoteName(midi), gutterW * 0.5, y);
    }

    const steps = state.steps || [];
    if (!steps.length) {
      ctx.fillStyle = '#737d8c';
      ctx.font = '500 14px "Instrument Sans", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Chargez un morceau pour commencer l’entraînement.', width * 0.5, height * 0.5);
      ctx.restore();
      return;
    }

    this._ensureTimeline(steps);

    const mode = state.mode || 'wait';
    const currentStepIdx = state.currentStepIdx || 0;
    const speed = state.speed || 1.0;

    if (mode === 'wait') {
      const targetAnchor = this._timelinePos[currentStepIdx] || 0;
      const dist = targetAnchor - this._visualAnchorPos;
      if (this._reducedMotion || Math.abs(dist) > 520 || Math.abs(dist) < 0.5) {
        this._visualAnchorPos = targetAnchor;
      } else {
        this._visualAnchorPos += dist * 0.24;
      }
    }

    const effectiveRhythmClock = (state.songTimeSec || 0) - (state.countInRemainingSec || 0) * speed;
    const stepX = (idx) => {
      if (mode === 'rhythm') {
        const dt = ((steps[idx].time_sec ?? idx * 0.6) - effectiveRhythmClock) / speed;
        return strikeX + dt * 235;
      }
      return strikeX + (this._timelinePos[idx] - this._visualAnchorPos);
    };

    // Strike beam glow
    let beamColor = 'rgba(232, 163, 58, 0.85)';
    if (this._beamFlash) {
      const age = nowMs - this._beamFlash.startMs;
      if (age < this._beamFlash.durationMs) {
        beamColor = this._beamFlash.color;
      } else {
        this._beamFlash = null;
      }
    }

    const beamGrad = ctx.createLinearGradient(strikeX - 24, 0, strikeX + 24, 0);
    beamGrad.addColorStop(0, 'rgba(232, 163, 58, 0)');
    beamGrad.addColorStop(0.5, 'rgba(232, 163, 58, 0.12)');
    beamGrad.addColorStop(1, 'rgba(232, 163, 58, 0)');
    ctx.fillStyle = beamGrad;
    ctx.fillRect(strikeX - 24, 0, 48, height);

    ctx.strokeStyle = beamColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(strikeX, 10);
    ctx.lineTo(strikeX, height - 10);
    ctx.stroke();

    // A-B Loop markers
    if (state.loopRange) {
      const { startIdx, endIdx } = state.loopRange;
      const xA = stepX(startIdx) - 24;
      const xB = stepX(endIdx) + 26;

      if (xB >= gutterW && xA <= width) {
        ctx.fillStyle = 'rgba(232, 163, 58, 0.07)';
        const clipStart = Math.max(gutterW, xA);
        const clipEnd = Math.min(width, xB);
        if (clipEnd > clipStart) {
          ctx.fillRect(clipStart, 0, clipEnd - clipStart, height);
        }
      }

      for (const [markerX, label] of [[xA, 'A'], [xB, 'B']]) {
        if (markerX < gutterW - 10 || markerX > width + 10) continue;
        ctx.strokeStyle = 'rgba(232, 163, 58, 0.78)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(markerX, 14);
        ctx.lineTo(markerX, height - 8);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#e8a33a';
        ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(label, markerX, 9);
      }
    }

    const matchedSet = state.matchedMidis instanceof Set ? state.matchedMidis : new Set();
    const stepResults = state.stepResults instanceof Map ? state.stepResults : new Map();

    // Render visible note steps
    for (let i = 0; i < steps.length; i++) {
      const x = stepX(i);
      if (x < gutterW - 70 || x > width + 90) continue;

      const step = steps[i];
      const positions = step.positions || [];
      if (!positions.length) continue;

      const isCurrent = !state.isFinished && i === currentStepIdx;
      const res = stepResults.get(i);
      const isHitPast = res === 'hit' || res === 'perfect' || res === 'good';
      const isMissedPast = res === 'miss' || res === 'skip';
      const inHistory = x < strikeX - 18 && !isCurrent;

      const nextX = i + 1 < steps.length ? stepX(i + 1) : x + 220;
      const maxSustainPx = Math.max(0, nextX - x - 26);
      const rawDur = step.duration_sec ? (mode === 'rhythm' ? (step.duration_sec / speed) * 235 : step.duration_sec * 110) : 0;
      const sustainPx = Math.min(maxSustainPx, Math.max(0, rawDur - 14));

      let melodyStr = 99;
      let minStr = 7;
      let maxStr = 0;
      for (const p of positions) {
        if (p.guitar_string < melodyStr) melodyStr = p.guitar_string;
        if (p.guitar_string < minStr) minStr = p.guitar_string;
        if (p.guitar_string > maxStr) maxStr = p.guitar_string;
      }

      ctx.save();
      if (inHistory) {
        ctx.globalAlpha = isMissedPast ? 0.45 : 0.35;
      }

      // Vertical chord stem connecting simultaneous notes
      if (positions.length > 1) {
        ctx.strokeStyle = isCurrent
          ? 'rgba(232, 163, 58, 0.78)'
          : 'rgba(91, 147, 214, 0.42)';
        ctx.lineWidth = isCurrent ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(x, laneY(minStr));
        ctx.lineTo(x, laneY(maxStr));
        ctx.stroke();
      }

      // Target step subtle column halo
      if (isCurrent) {
        ctx.strokeStyle = 'rgba(232, 163, 58, 0.28)';
        ctx.lineWidth = 1.5;
        drawRoundedRect(ctx, x - 22, laneY(1) - 16, 44, laneY(6) - laneY(1) + 32, 8);
        ctx.stroke();
      }

      for (const p of positions) {
        const y = laneY(p.guitar_string);
        const isMelody = p.guitar_string === melodyStr;
        const isMatched = isHitPast || (isCurrent && matchedSet.has(p.midi));

        let fill = isMelody ? '#e8a33a' : '#2f68ad';
        let stroke = isMelody ? '#fae1b5' : '#a8caf2';
        let textCol = isMelody ? '#171208' : '#f7faff';
        let tailFill = isMelody ? 'rgba(232, 163, 58, 0.22)' : 'rgba(76, 130, 195, 0.24)';

        if (isMatched) {
          fill = '#3fb984';
          stroke = '#cbf5e2';
          textCol = '#062315';
          tailFill = 'rgba(63, 185, 132, 0.24)';
        } else if (isMissedPast) {
          fill = '#3a1c22';
          stroke = '#e05d6f';
          textCol = '#fecdd3';
          tailFill = 'rgba(224, 93, 111, 0.16)';
        }

        // Sustain bar
        if (sustainPx > 8) {
          ctx.fillStyle = tailFill;
          drawRoundedRect(ctx, x + 10, y - 5, sustainPx, 10, 4);
          ctx.fill();
        }

        // Note capsule
        const w = p.finger > 0 ? 40 : 32;
        const h = 24;
        const rx = x - w * 0.5;
        const ry = y - h * 0.5;

        if (isCurrent) {
          ctx.shadowColor = isMatched ? 'rgba(63, 185, 132, 0.6)' : 'rgba(232, 163, 58, 0.45)';
          ctx.shadowBlur = 8;
        }
        ctx.fillStyle = fill;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = isCurrent ? 2 : 1.3;
        drawRoundedRect(ctx, rx, ry, w, h, 7);
        ctx.fill();
        ctx.stroke();
        ctx.shadowBlur = 0;

        ctx.fillStyle = textCol;
        ctx.textBaseline = 'middle';
        if (p.finger > 0) {
          ctx.font = '700 12px "JetBrains Mono", monospace';
          ctx.textAlign = 'right';
          ctx.fillText(String(p.fret), x + 1, y + 0.5);
          ctx.font = '600 9px "JetBrains Mono", monospace';
          ctx.textAlign = 'left';
          ctx.fillText(`D${p.finger}`, x + 3, y + 1);
        } else {
          ctx.font = '700 12px "JetBrains Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(String(p.fret), x, y + 0.5);
        }
      }

      ctx.restore();
    }

    // Active hit/miss ripple effects & judgment labels
    this._effects = this._effects.filter((fx) => nowMs - fx.startMs < fx.durationMs);
    for (const fx of this._effects) {
      const t = (nowMs - fx.startMs) / fx.durationMs;
      const alpha = Math.max(0, 1 - t);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = fx.color;
      ctx.lineWidth = 2.5;
      for (const gStr of fx.strings) {
        const radius = 14 + t * 22;
        ctx.beginPath();
        ctx.arc(strikeX, laneY(gStr), radius, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (fx.label) {
        ctx.fillStyle = fx.color;
        ctx.font = '700 14px "Instrument Sans", system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(fx.label, strikeX + 12, 16 + (1 - t) * -6);
      }
      ctx.restore();
    }

    // Rhythm count-in badge (3 - 2 - 1)
    if (mode === 'rhythm' && state.countInRemainingSec > 0 && state.isRunning && !state.isPaused) {
      const beatNum = Math.min(3, Math.max(1, Math.ceil(state.countInRemainingSec / 0.7)));
      ctx.save();
      ctx.fillStyle = 'rgba(21, 23, 26, 0.92)';
      drawRoundedRect(ctx, width * 0.5 - 48, height * 0.5 - 38, 96, 76, 12);
      ctx.fill();
      ctx.strokeStyle = '#e8a33a';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#e8a33a';
      ctx.font = '700 38px "Instrument Sans", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(beatNum), width * 0.5, height * 0.5 + 1);
      ctx.restore();
    }

    ctx.restore();
  }
}
