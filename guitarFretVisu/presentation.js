const PROJECT_NAME = 'FretSense';
const AUTHOR_NAME = 'Yacine Ait Ali Yahia';
const STANDARD_TUNING = [40, 45, 50, 55, 59, 64]; // E2, A2, D3, G3, B3, E4
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const TOTAL_SLIDES = 6;

const EXPAND_ICON_SVG = `
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <polyline points="15 3 21 3 21 9"/>
    <polyline points="9 21 3 21 3 15"/>
    <line x1="21" y1="3" x2="14" y2="10"/>
    <line x1="3" y1="21" x2="10" y2="14"/>
  </svg>
`;

const COMPRESS_ICON_SVG = `
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <polyline points="4 14 10 14 10 20"/>
    <polyline points="20 10 14 10 14 4"/>
    <line x1="14" y1="10" x2="21" y2="3"/>
    <line x1="3" y1="21" x2="10" y2="14"/>
  </svg>
`;

function initPresentation() {
  const overlayEl = document.getElementById('presentationOverlay');
  const enterBtn = document.getElementById('enterPresentationBtn');
  if (!overlayEl || !enterBtn) return;

  const app = window.FretboardApp;
  let currentSlide = 1;
  let soundEnabled = true;
  let audioCtx = null;
  const activeVoices = new Set();

  let stopBioPlayback = () => {};
  let refreshHandBox = () => {};

  function getAudioCtx() {
    if (!audioCtx) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctor();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  function stopAudio() {
    if (!audioCtx) return;
    const now = audioCtx.currentTime;
    for (const v of activeVoices) {
      try {
        v.gain.gain.cancelScheduledValues(now);
        v.gain.gain.setTargetAtTime(0.0001, now, 0.015);
        v.source.stop(now + 0.08);
      } catch (_) {
        // already stopped
      }
    }
    activeVoices.clear();
  }

  function pluck(guitarString, fret, delaySec = 0, durationSec = 1.45) {
    if (!soundEnabled) return;
    const pyIdx = 6 - Number(guitarString);
    if (pyIdx < 0 || pyIdx > 5) return;

    const midi = STANDARD_TUNING[pyIdx] + Number(fret);
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    const ctx = getAudioCtx();
    const sr = ctx.sampleRate;
    const ringSec = Math.min(2.4, Math.max(0.25, durationSec) + 0.25);
    const totalSamples = Math.floor(sr * ringSec);
    const periodSamples = Math.max(2, Math.round(sr / freq));

    const buffer = ctx.createBuffer(1, totalSamples, sr);
    const data = buffer.getChannelData(0);
    const ring = new Float32Array(periodSamples);
    let prev = 0;
    for (let i = 0; i < periodSamples; i++) {
      const white = Math.random() * 2 - 1;
      ring[i] = 0.55 * white + 0.45 * prev;
      prev = ring[i];
    }

    const damping = 0.994 - (6 - guitarString) * 0.0005;
    let idx = 0;
    for (let i = 0; i < totalSamples; i++) {
      const next = (idx + 1) % periodSamples;
      const sample = ring[idx];
      data[i] = sample * 0.32;
      ring[idx] = ((sample + ring[next]) * 0.5) * damping;
      idx = next;
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 2850;

    const gain = ctx.createGain();
    const startTime = ctx.currentTime + Math.max(0, delaySec);
    const releaseAt = startTime + Math.max(0.1, durationSec);
    gain.gain.setValueAtTime(0.76, startTime);
    gain.gain.exponentialRampToValueAtTime(0.2, releaseAt);
    gain.gain.setTargetAtTime(0.0001, releaseAt, 0.06);

    source.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);

    const voice = { source, gain };
    activeVoices.add(voice);
    source.onended = () => activeVoices.delete(voice);
    source.start(startTime);
    source.stop(startTime + ringSec);
  }

  function strum(positions, durationSec = 1.5) {
    if (!Array.isArray(positions) || !positions.length) return;
    const sorted = positions.slice().sort((a, b) => b.g - a.g);
    const spacing = sorted.length > 2 ? 0.014 : 0;
    sorted.forEach((p, idx) => pluck(p.g, p.f, idx * spacing, durationSec));
  }

  function buildOverlayMarkup() {
    const arrowSvg = `
      <div class="pres-flow-arrow" aria-hidden="true">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="13 6 19 12 13 18"/></svg>
      </div>
    `;

    overlayEl.innerHTML = `
      <div class="pres-top-tools">
        <button type="button" class="pres-icon-btn is-active" id="presSoundBtn" aria-pressed="true" title="Toggle piano audio (M)">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
            <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
          </svg>
        </button>
        <button type="button" class="pres-fs-btn" id="presFullscreenBtn" aria-pressed="false" title="Toggle Fullscreen (F)">
          <span id="presFsIcon" style="display:inline-flex;align-items:center;">${EXPAND_ICON_SVG}</span>
          <span id="presFsLabel">Fullscreen</span>
        </button>
        <button type="button" class="pres-icon-btn" id="presCloseBtn" title="Return to Studio (Esc)" aria-label="Return to Studio">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18"/>
            <line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>
      </div>

      <div class="pres-stage">

        <!-- Slide 1: Cover (Static) -->
        <section class="pres-slide" data-pres-slide="1" aria-label="Cover page">
          <div class="pres-cover-top">
            <h1 class="pres-h1">${PROJECT_NAME}</h1>
            <div class="pres-kw-row">
              <span class="pres-kw is-gold">MIR</span>
              <span class="pres-kw">Biomechanical Tablature</span>
              <span class="pres-kw">Guitar Learning</span>
            </div>
            <div class="pres-cover-author">${AUTHOR_NAME}</div>
          </div>

          <div class="pres-cover-neck" aria-hidden="true">
            <div class="pres-cover-frets">
              <div class="pres-cover-fret"></div>
              <div class="pres-cover-fret"></div>
              <div class="pres-cover-fret inlay"></div>
              <div class="pres-cover-fret"></div>
              <div class="pres-cover-fret inlay"></div>
              <div class="pres-cover-fret"></div>
              <div class="pres-cover-fret inlay"></div>
              <div class="pres-cover-fret"></div>
            </div>
            <div class="pres-cover-strings">
              <div class="pres-cover-str" style="--wh:4.5px;"><span class="pres-cover-peg">E2</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">01 · Overview</span></span></div>
              <div class="pres-cover-str" style="--wh:3.7px;"><span class="pres-cover-peg">A2</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">02 · The Problem</span></span></div>
              <div class="pres-cover-str" style="--wh:3px;"><span class="pres-cover-peg">D3</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">03 · Solution Part 1 — MIR</span></span></div>
              <div class="pres-cover-str" data-wire="steel" style="--wh:2.4px;"><span class="pres-cover-peg">G3</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">04 · Solution Part 2 — Biomechanics</span></span></div>
              <div class="pres-cover-str" data-wire="steel" style="--wh:1.9px;"><span class="pres-cover-peg">B3</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">05 · Live Demo</span></span></div>
              <div class="pres-cover-str" data-wire="steel" style="--wh:1.4px;"><span class="pres-cover-peg">E4</span><span class="pres-cover-lane"><span class="pres-cover-wire"></span><span class="pres-cover-tag">${PROJECT_NAME}</span></span></div>
            </div>
          </div>

          <div class="pres-cover-actions">
            <button type="button" class="pres-cta" id="presStartBtn">Start Presentation →</button>
          </div>
        </section>

        <!-- Slide 2: Overview (Static) -->
        <section class="pres-slide" data-pres-slide="2" hidden aria-label="Project overview">
          <div class="pres-slide-head">
            <h2 class="pres-h2">What Is ${PROJECT_NAME}?</h2>
          </div>

          <div class="pres-pillars">
            <div class="pres-pillar">
              <div class="pres-pillar-icon" aria-hidden="true">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round">
                  <path d="M9 18V5l12-2v13"/>
                  <circle cx="6" cy="18" r="3"/>
                  <circle cx="18" cy="16" r="3"/>
                </svg>
              </div>
              <h3>Music Information Retrieval (MIR)</h3>
              <div class="pres-kw-row">
                <span class="pres-kw">Stem Separation</span>
                <span class="pres-kw">Pitch &amp; Onset</span>
                <span class="pres-kw is-gold">String Timbre</span>
              </div>
            </div>

            <div class="pres-pillar">
              <div class="pres-pillar-icon" aria-hidden="true">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                  <rect x="2" y="6" width="20" height="12" rx="2"/>
                  <line x1="7" y1="6" x2="7" y2="18"/>
                  <line x1="12" y1="6" x2="12" y2="18"/>
                  <line x1="17" y1="6" x2="17" y2="18"/>
                  <circle cx="9.5" cy="10.5" r="1.4" fill="currentColor" stroke="none"/>
                  <circle cx="14.5" cy="13.5" r="1.4" fill="currentColor" stroke="none"/>
                </svg>
              </div>
              <h3>Biomechanical Tablature Arranger</h3>
              <div class="pres-kw-row">
                <span class="pres-kw">Hand Constraints</span>
                <span class="pres-kw">Ergonomic Cost</span>
                <span class="pres-kw is-sage">Viterbi Solver</span>
              </div>
            </div>
          </div>

          <div class="pres-flow-diagram" aria-label="End-to-end pipeline">
            <div class="pres-flow-node">
              <strong>Audio · YouTube · MIDI · Mic</strong>
              <span class="pres-kw">Raw Input</span>
            </div>
            ${arrowSvg}
            <div class="pres-flow-node is-gold">
              <strong>MIR + Viterbi Engine</strong>
              <span class="pres-kw is-gold">Core Pipeline</span>
            </div>
            ${arrowSvg}
            <div class="pres-flow-node">
              <strong>Tablature &amp; Coach</strong>
              <span class="pres-kw is-sage">Playable Output</span>
            </div>
          </div>
        </section>

        <!-- Slide 3: The Problem (ONLY Interactive Slide: 3-Octave Piano vs Guitar Visual) -->
        <section class="pres-slide" data-pres-slide="3" hidden aria-label="The problem">
          <div class="pres-slide-head">
            <h2 class="pres-h2">One Chord on Piano. Dozens on Guitar.</h2>

            <div class="pres-seg" id="presProbPresets" role="group" aria-label="Chord and note presets">
              <button type="button" class="pres-pill is-gold" data-prob-preset="Cmaj">C Major</button>
              <button type="button" class="pres-pill" data-prob-preset="Amin">A Minor</button>
              <button type="button" class="pres-pill" data-prob-preset="E4">Single E4</button>
            </div>
          </div>

          <div class="pres-piano-wrap">
            <svg class="pres-piano-svg" id="presPianoSvg" viewBox="0 0 900 122" role="img" aria-label="Interactive 3-octave piano"></svg>
          </div>

          <div class="pres-fret-scroll">
            <div class="pres-fretboard" id="presProbFretboard"></div>
          </div>

          <div class="pres-stats-row">
            <div class="pres-stat">
              <span class="pres-stat-num" id="presProbPianoNum">1</span>
              <span class="pres-stat-label" id="presProbPianoLabel">Piano Shape (3 Octaves)</span>
            </div>
            <div class="pres-stat">
              <span class="pres-stat-num is-gold" id="presProbGuitarNum">11</span>
              <span class="pres-stat-label" id="presProbGuitarLabel">Guitar Positions (C4–E4–G4)</span>
            </div>
          </div>
        </section>

        <!-- Slide 4: Solution Part 1 — MIR (Static Visual Pipeline) -->
        <section class="pres-slide" data-pres-slide="4" hidden aria-label="Music Information Retrieval">
          <div class="pres-slide-head">
            <h2 class="pres-h2">Part 1: Music Information Retrieval</h2>
            <span class="pres-kw is-gold">Audio → Clean Note Stream</span>
          </div>

          <div class="pres-mir-flow">
            <div class="pres-mir-card">
              <span class="pres-mir-badge">01 · Separation</span>
              <h3>Demucs</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">Solo vs. Band</span>
                <span class="pres-kw">Guitar Stem</span>
              </div>
              <span class="pres-mir-metric">0.57 GB VRAM</span>
            </div>

            ${arrowSvg}

            <div class="pres-mir-card">
              <span class="pres-mir-badge">02 · Transcription</span>
              <h3>Neural Models</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">Classical (GAPS)</span>
                <span class="pres-kw">Folk (FL)</span>
              </div>
              <span class="pres-mir-metric">93.8% F1 Score</span>
            </div>

            ${arrowSvg}

            <div class="pres-mir-card">
              <span class="pres-mir-badge">03 · Timbre</span>
              <h3>CQT &amp; Role Split</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">String Classifier</span>
                <span class="pres-kw">Lead / Rhythm</span>
              </div>
              <span class="pres-mir-metric">90.2% String Acc.</span>
            </div>

            ${arrowSvg}

            <div class="pres-mir-card">
              <span class="pres-mir-badge">04 · Note Grid</span>
              <h3>Event Stream</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">50 ms Onset Slices</span>
                <span class="pres-kw">Rhythm &amp; Pitch</span>
              </div>
              <span class="pres-mir-metric">Instant Re-Tab</span>
            </div>
          </div>

          <div class="pres-io-strip">
            <span class="pres-kw">MP3 / WAV</span>
            <span class="pres-kw">YouTube</span>
            <span class="pres-kw">MIDI</span>
            <span class="pres-kw">Live Mic</span>
            ${arrowSvg}
            <span class="pres-kw is-gold">Pitch + Onset + String Probs</span>
          </div>
        </section>

        <!-- Slide 5: Solution Part 2 — Biomechanical Arranger (Interactive Viterbi Comparator) -->
        <section class="pres-slide" data-pres-slide="5" hidden aria-label="Biomechanical Fretboard Arranger">
          <div class="pres-slide-head">
            <h2 class="pres-h2">Part 2: Biomechanical Arranger</h2>

            <div class="pres-bio-controls">
              <div class="pres-seg" id="presBioSolverGroup" role="group" aria-label="Solver mode">
                <button type="button" class="pres-pill is-sage" data-bio-solver="viterbi">Viterbi Optimal</button>
                <button type="button" class="pres-pill" data-bio-solver="naive">Naive</button>
              </div>
              <button type="button" class="pres-pill pres-play-btn" id="presBioPlayBtn">Play</button>
              <div class="pres-seg" id="presBioCaseGroup" role="group" aria-label="Song example">
                <button type="button" class="pres-pill is-gold" data-bio-case="asturias">Asturias</button>
                <button type="button" class="pres-pill" data-bio-case="progression">C–Am–F–G</button>
              </div>
            </div>
          </div>

          <div class="pres-bio-flow">
            <div class="pres-bio-card">
              <h3>1. Constraints</h3>
              <div class="pres-kw-row">
                <span class="pres-kw">1 Note / String</span>
                <span class="pres-kw">4–5 Fret Span</span>
                <span class="pres-kw">4 Fingers + Barre</span>
              </div>
            </div>

            ${arrowSvg}

            <div class="pres-bio-card">
              <h3>2. Cost Model</h3>
              <div class="pres-kw-row">
                <span class="pres-kw">Jump Penalty</span>
                <span class="pres-kw">Stretch Cost</span>
                <span class="pres-kw is-sage">Pivot Bonus</span>
              </div>
            </div>

            ${arrowSvg}

            <div class="pres-bio-card">
              <h3>3. Viterbi Trellis (&lt; 0.2 s)</h3>
              <svg class="pres-trellis-svg" viewBox="0 0 320 96" role="img" aria-label="Viterbi shortest path diagram">
                <g stroke="rgba(247,236,218,0.22)" stroke-width="1.4">
                  <line x1="34" y1="20" x2="120" y2="20"/>
                  <line x1="34" y1="20" x2="120" y2="48"/>
                  <line x1="34" y1="48" x2="120" y2="76"/>
                  <line x1="34" y1="76" x2="120" y2="48"/>
                  <line x1="120" y1="20" x2="204" y2="20"/>
                  <line x1="120" y1="48" x2="204" y2="76"/>
                  <line x1="120" y1="76" x2="204" y2="48"/>
                  <line x1="204" y1="20" x2="286" y2="48"/>
                  <line x1="204" y1="76" x2="286" y2="76"/>
                </g>
                <polyline points="34,48 120,20 204,48 286,20" fill="none" stroke="#f2be3e" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
                <g fill="#6d5843">
                  <circle cx="34" cy="20" r="5.5"/><circle cx="34" cy="76" r="5.5"/>
                  <circle cx="120" cy="48" r="5.5"/><circle cx="120" cy="76" r="5.5"/>
                  <circle cx="204" cy="20" r="5.5"/><circle cx="204" cy="76" r="5.5"/>
                  <circle cx="286" cy="48" r="5.5"/><circle cx="286" cy="76" r="5.5"/>
                </g>
                <g fill="#f2be3e">
                  <circle cx="34" cy="48" r="6.8"/>
                  <circle cx="120" cy="20" r="6.8"/>
                  <circle cx="204" cy="48" r="6.8"/>
                  <circle cx="286" cy="20" r="6.8"/>
                </g>
              </svg>
            </div>
          </div>

          <div class="pres-hand-wrap">
            <div class="pres-hand-box is-sage" id="presBioHandBox">
              <span class="pres-hand-tag" id="presBioHandTag">Position VII</span>
            </div>
            <div class="pres-fret-scroll">
              <div class="pres-fretboard is-interactive" id="presBioFretboard"></div>
            </div>
          </div>

          <div class="pres-stats-row">
            <div class="pres-stat">
              <span class="pres-stat-num is-sage" id="presBioTravelNum">0 frets</span>
              <span class="pres-stat-label" id="presBioTravelLabel">Hand Shift</span>
            </div>
            <div class="pres-stat">
              <span class="pres-stat-num is-gold" id="presBioBenchNum">86.2% / 100%</span>
              <span class="pres-stat-label" id="presBioBenchLabel">String Accuracy</span>
            </div>
          </div>
        </section>

        <!-- Slide 6: Live Demo (Static Visual Cards + Single Open Studio Button) -->
        <section class="pres-slide" data-pres-slide="6" hidden aria-label="Live demo">
          <div class="pres-slide-head">
            <h2 class="pres-h2">Live Demo</h2>
            <span class="pres-kw is-gold">With Guitar or Screen</span>
          </div>

          <div class="pres-demo-grid">
            <div class="pres-demo-card">
              <div class="pres-pillar-icon" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
              </div>
              <h3>Arrange &amp; Playback</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">Tunings &amp; Capo</span>
                <span class="pres-kw">Difficulty Levels</span>
                <span class="pres-kw is-gold">MusicXML Export</span>
              </div>
            </div>

            <div class="pres-demo-card">
              <div class="pres-pillar-icon" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
              </div>
              <h3>Audio &amp; YouTube</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">MP3 / WAV / MIDI</span>
                <span class="pres-kw">YouTube URL</span>
                <span class="pres-kw is-gold">Live AI Pipeline</span>
              </div>
            </div>

            <div class="pres-demo-card">
              <div class="pres-pillar-icon" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/></svg>
              </div>
              <h3>Practice Coach</h3>
              <div class="pres-kw-col">
                <span class="pres-kw">Guitar Microphone</span>
                <span class="pres-kw">Virtual Fretboard</span>
                <span class="pres-kw is-sage">Real-Time Feedback</span>
              </div>
            </div>
          </div>

          <div class="pres-demo-footer">
            <div class="pres-kw-row">
              <span class="pres-kw">Ready in Studio</span>
            </div>
            <button type="button" class="pres-cta" id="presEnterStudioBtn">Open Studio →</button>
          </div>
        </section>

      </div>

      <nav class="pres-pager" aria-label="Slide navigation">
        <button type="button" class="pres-icon-btn" id="presPrevBtn" aria-label="Previous slide">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"/></svg>
        </button>
        <div class="pres-dots" id="presDots">
          <button type="button" class="pres-dot is-active" data-pres-dot="1" aria-label="Slide 1"></button>
          <button type="button" class="pres-dot" data-pres-dot="2" aria-label="Slide 2"></button>
          <button type="button" class="pres-dot" data-pres-dot="3" aria-label="Slide 3"></button>
          <button type="button" class="pres-dot" data-pres-dot="4" aria-label="Slide 4"></button>
          <button type="button" class="pres-dot" data-pres-dot="5" aria-label="Slide 5"></button>
          <button type="button" class="pres-dot" data-pres-dot="6" aria-label="Slide 6"></button>
        </div>
        <span class="pres-pager-num" id="presPagerNum">1 / 6</span>
        <button type="button" class="pres-icon-btn" id="presNextBtn" aria-label="Next slide">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>
        </button>
      </nav>
    `;
  }

  function buildVisualFretboard(containerEl, onCellClick = null) {
    containerEl.innerHTML = '';
    const maxFret = 15;
    const cols = ['50px', '42px'];
    for (let f = 1; f <= maxFret; f++) {
      cols.push(`${(1.32 - (f - 1) * 0.032).toFixed(3)}fr`);
    }
    containerEl.style.gridTemplateColumns = cols.join(' ');

    const corner = document.createElement('div');
    corner.className = 'pres-mf-head';
    containerEl.appendChild(corner);

    for (let f = 0; f <= maxFret; f++) {
      const h = document.createElement('div');
      h.className = 'pres-mf-head' + ([3, 5, 7, 9, 12, 15].includes(f) ? ' inlay' : '');
      h.textContent = String(f);
      containerEl.appendChild(h);
    }

    const widths = ['1.4px', '1.8px', '2.3px', '2.9px', '3.5px', '4.2px'];
    for (let gStr = 1; gStr <= 6; gStr++) {
      const openMidi = STANDARD_TUNING[6 - gStr];
      const lbl = document.createElement('div');
      lbl.className = 'pres-mf-str';
      lbl.textContent = `${NOTE_NAMES[openMidi % 12]}${Math.floor(openMidi / 12) - 1}`;
      containerEl.appendChild(lbl);

      for (let f = 0; f <= maxFret; f++) {
        const cell = document.createElement('div');
        cell.className = 'pres-mf-cell' + (f === 0 ? ' is-open' : '');
        cell.dataset.gstr = String(gStr);
        cell.dataset.fret = String(f);
        cell.style.setProperty('--thick', widths[gStr - 1]);

        if ([3, 5, 7, 9, 15].includes(f) && gStr === 3) {
          const inlay = document.createElement('span');
          inlay.className = 'pres-mf-inlay';
          inlay.style.bottom = '-4px';
          cell.appendChild(inlay);
        }
        if (f === 12 && (gStr === 2 || gStr === 5)) {
          const inlay = document.createElement('span');
          inlay.className = 'pres-mf-inlay';
          inlay.style.bottom = '-4px';
          cell.appendChild(inlay);
        }

        const dot = document.createElement('span');
        dot.className = 'pres-mf-dot';
        dot.dataset.midi = String(openMidi + f);
        cell.appendChild(dot);

        if (typeof onCellClick === 'function') {
          cell.addEventListener('click', () => {
            onCellClick(gStr, f, openMidi + f);
          });
        }

        containerEl.appendChild(cell);
      }
    }
  }

  function initProblemWidget() {
    const pianoSvg = document.getElementById('presPianoSvg');
    const fretEl = document.getElementById('presProbFretboard');
    const presetsEl = document.getElementById('presProbPresets');
    const pianoNumEl = document.getElementById('presProbPianoNum');
    const pianoLblEl = document.getElementById('presProbPianoLabel');
    const guitarNumEl = document.getElementById('presProbGuitarNum');
    const guitarLblEl = document.getElementById('presProbGuitarLabel');

    // Default: C Major triad (C4, E4, G4)
    const PRESETS = {
      Cmaj: {
        midis: [60, 64, 67],
        label: 'Guitar Positions (C4–E4–G4)',
        pianoLabel: 'Piano Shape (3 Octaves)',
        sample: [{ g: 5, f: 3 }, { g: 4, f: 2 }, { g: 3, f: 0 }, { g: 2, f: 1 }, { g: 1, f: 0 }],
      },
      Amin: {
        midis: [57, 60, 64],
        label: 'Guitar Positions (A3–C4–E4)',
        pianoLabel: 'Piano Shape (3 Octaves)',
        sample: [{ g: 5, f: 0 }, { g: 4, f: 2 }, { g: 3, f: 2 }, { g: 2, f: 1 }, { g: 1, f: 0 }],
      },
      E4: {
        midis: [64],
        label: 'Guitar Positions (0–15 Frets)',
        pianoLabel: 'Key / Octave on Piano',
        sample: [{ g: 1, f: 0 }],
      },
    };

    let selectedMidis = new Set(PRESETS.Cmaj.midis);
    let activePresetKey = 'Cmaj';

    function renderPiano() {
      pianoSvg.innerHTML = '';
      // 3 full octaves: C3 (48) to B5 (83) -> 21 white keys
      const whiteMidis = [];
      for (let m = 48; m <= 83; m++) {
        if (![1, 3, 6, 8, 10].includes(m % 12)) whiteMidis.push(m);
      }
      const wW = 900 / whiteMidis.length;
      const whiteX = new Map();

      whiteMidis.forEach((m, idx) => {
        const x = idx * wW;
        whiteX.set(m, x);
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x.toFixed(2));
        rect.setAttribute('y', '0');
        rect.setAttribute('width', wW.toFixed(2));
        rect.setAttribute('height', '96');
        rect.setAttribute('rx', '3');
        rect.dataset.midi = String(m);
        rect.classList.add('pres-pkey', 'white');
        rect.addEventListener('click', () => selectSingleMidi(m));
        pianoSvg.appendChild(rect);

        if (m % 12 === 0) {
          const txt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
          txt.setAttribute('x', (x + wW / 2).toFixed(2));
          txt.setAttribute('y', '87');
          txt.setAttribute('text-anchor', 'middle');
          txt.setAttribute('font-size', '11');
          txt.setAttribute('font-weight', '700');
          txt.setAttribute('fill', '#4b3827');
          txt.setAttribute('pointer-events', 'none');
          txt.textContent = `C${Math.floor(m / 12) - 1}`;
          pianoSvg.appendChild(txt);
        }
      });

      for (let m = 48; m <= 83; m++) {
        if (![1, 3, 6, 8, 10].includes(m % 12)) continue;
        const px = whiteX.get(m - 1);
        if (px === undefined) continue;
        const bW = wW * 0.62;
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', (px + wW - bW / 2).toFixed(2));
        rect.setAttribute('y', '0');
        rect.setAttribute('width', bW.toFixed(2));
        rect.setAttribute('height', '58');
        rect.setAttribute('rx', '2');
        rect.dataset.midi = String(m);
        rect.classList.add('pres-pkey', 'black');
        rect.addEventListener('click', () => selectSingleMidi(m));
        pianoSvg.appendChild(rect);
      }

      const octaves = ['Octave 3', 'Octave 4', 'Octave 5'];
      octaves.forEach((label, i) => {
        const x1 = i * 7 * wW + 4;
        const x2 = (i + 1) * 7 * wW - 4;
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', x1.toFixed(1));
        line.setAttribute('x2', x2.toFixed(1));
        line.setAttribute('y1', '104');
        line.setAttribute('y2', '104');
        line.setAttribute('stroke', 'rgba(242, 190, 62, 0.5)');
        line.setAttribute('stroke-width', '1.6');
        pianoSvg.appendChild(line);

        const t = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        t.setAttribute('x', ((x1 + x2) / 2).toFixed(1));
        t.setAttribute('y', '119');
        t.setAttribute('text-anchor', 'middle');
        t.setAttribute('font-size', '12');
        t.setAttribute('font-weight', '600');
        t.setAttribute('fill', '#dfd0b8');
        t.textContent = label;
        pianoSvg.appendChild(t);
      });
    }

    function updateProblemView(playSound = false) {
      const pitchClasses = new Set(Array.from(selectedMidis).map((m) => m % 12));

      pianoSvg.querySelectorAll('.pres-pkey').forEach((key) => {
        const m = Number(key.dataset.midi);
        const isExact = selectedMidis.has(m);
        const isEcho = !isExact && pitchClasses.has(m % 12);
        key.classList.toggle('is-selected', isExact);
        key.classList.toggle('is-echo', isEcho);
      });

      let count15 = 0;
      let firstHit = null;
      fretEl.querySelectorAll('.pres-mf-dot').forEach((dot) => {
        const cell = dot.parentElement;
        const m = Number(dot.dataset.midi);
        const hit = selectedMidis.has(m);
        dot.classList.remove('is-gold', 'is-open-ring');
        dot.textContent = '';
        if (hit) {
          count15++;
          dot.classList.add('is-gold');
          if (Number(cell.dataset.fret) === 0) dot.classList.add('is-open-ring');
          dot.textContent = `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`;
          if (!firstHit) {
            firstHit = { g: Number(cell.dataset.gstr), f: Number(cell.dataset.fret) };
          }
        }
      });

      const preset = PRESETS[activePresetKey];
      if (preset) {
        pianoNumEl.textContent = '1';
        pianoLblEl.textContent = preset.pianoLabel;
        guitarNumEl.textContent = String(count15);
        guitarLblEl.textContent = preset.label;
        if (playSound) strum(preset.sample);
      } else {
        const m = Array.from(selectedMidis)[0];
        const noteName = `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`;
        pianoNumEl.textContent = '1';
        pianoLblEl.textContent = 'Key / Octave on Piano';
        guitarNumEl.textContent = String(count15);
        guitarLblEl.textContent = `Guitar Positions (${noteName})`;
        if (playSound && firstHit) pluck(firstHit.g, firstHit.f, 0, 1.35);
      }
    }

    function selectSingleMidi(midi) {
      activePresetKey = null;
      presetsEl.querySelectorAll('.pres-pill').forEach((b) => b.classList.remove('is-gold'));
      selectedMidis = new Set([midi]);
      updateProblemView(true);
    }

    presetsEl.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-prob-preset]');
      if (!btn) return;
      const key = btn.dataset.probPreset;
      const preset = PRESETS[key];
      if (!preset) return;
      activePresetKey = key;
      presetsEl.querySelectorAll('.pres-pill').forEach((b) => b.classList.remove('is-gold'));
      btn.classList.add('is-gold');
      selectedMidis = new Set(preset.midis);
      updateProblemView(true);
    });

    renderPiano();
    buildVisualFretboard(fretEl);
    updateProblemView(false);
  }

  function initBiomechWidget() {
    const solverGroup = document.getElementById('presBioSolverGroup');
    const caseGroup = document.getElementById('presBioCaseGroup');
    const playBtn = document.getElementById('presBioPlayBtn');
    const fretEl = document.getElementById('presBioFretboard');
    const handBox = document.getElementById('presBioHandBox');
    const handTag = document.getElementById('presBioHandTag');
    const travelNum = document.getElementById('presBioTravelNum');
    const travelLabel = document.getElementById('presBioTravelLabel');
    const benchNum = document.getElementById('presBioBenchNum');
    const benchLabel = document.getElementById('presBioBenchLabel');

    const CASES = {
      asturias: {
        tempoMs: 300,
        viterbi: {
          tone: 'is-sage',
          travel: '0 frets',
          travelLabel: 'Hand Shift',
          bench: '86.2% / 100%',
          benchLabel: 'String Accuracy',
          steps: [
            { pos: [{ g: 5, f: 7 }], hand: [7, 10], tag: 'Position VII' },
            { pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Open B · Hand VII' },
            { pos: [{ g: 5, f: 8 }], hand: [7, 10], tag: 'Position VII' },
            { pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Open B · Hand VII' },
            { pos: [{ g: 5, f: 10 }], hand: [7, 10], tag: 'Position VII' },
            { pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Open B · Hand VII' },
            { pos: [{ g: 4, f: 7 }], hand: [7, 10], tag: 'Position VII' },
            { pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Open B · Hand VII' },
          ],
        },
        naive: {
          tone: 'is-terra',
          travel: '57 frets',
          travelLabel: 'Hand Travel',
          bench: '796',
          benchLabel: 'Open-String Errors',
          steps: [
            { pos: [{ g: 5, f: 7 }], hand: [7, 10], tag: 'Fret 7' },
            { pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Jump to fret 0' },
            { pos: [{ g: 5, f: 8 }], hand: [8, 11], tag: 'Jump +8' },
            { pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Jump to fret 0' },
            { pos: [{ g: 5, f: 10 }], hand: [10, 13], tag: 'Jump +10' },
            { pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Jump to fret 0' },
            { pos: [{ g: 4, f: 7 }], hand: [7, 10], tag: 'Jump +7' },
            { pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Jump to fret 0' },
          ],
        },
      },
      progression: {
        tempoMs: 740,
        viterbi: {
          tone: 'is-sage',
          travel: '1 fret',
          travelLabel: 'Total Shift',
          bench: '3 pivots',
          benchLabel: 'Anchored Fingers',
          steps: [
            { pos: [{ g: 5, f: 3 }, { g: 4, f: 2 }, { g: 3, f: 0 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: 'Position I' },
            { pos: [{ g: 5, f: 0 }, { g: 4, f: 2 }, { g: 3, f: 2 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: '2 pivots kept' },
            { pos: [{ g: 6, f: 1 }, { g: 5, f: 3 }, { g: 4, f: 3 }, { g: 3, f: 2 }, { g: 2, f: 1 }], hand: [1, 4], tag: '1 pivot kept' },
            { pos: [{ g: 6, f: 3 }, { g: 5, f: 2 }, { g: 4, f: 0 }, { g: 3, f: 0 }, { g: 2, f: 0 }], hand: [2, 5], tag: 'Slide +1' },
          ],
        },
        naive: {
          tone: 'is-terra',
          travel: '5 frets',
          travelLabel: 'Hand Travel',
          bench: '1 pivot',
          benchLabel: 'Anchored Finger',
          steps: [
            { pos: [{ g: 6, f: 8 }, { g: 5, f: 7 }, { g: 4, f: 5 }, { g: 3, f: 5 }, { g: 2, f: 5 }], hand: [5, 8], tag: 'Frets 5–8' },
            { pos: [{ g: 5, f: 0 }, { g: 4, f: 2 }, { g: 3, f: 2 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: 'Leap −4 frets' },
            { pos: [{ g: 6, f: 1 }, { g: 5, f: 3 }, { g: 4, f: 3 }, { g: 3, f: 2 }, { g: 2, f: 1 }], hand: [1, 4], tag: 'Barre fret 1' },
            { pos: [{ g: 6, f: 3 }, { g: 5, f: 2 }, { g: 4, f: 0 }, { g: 3, f: 0 }, { g: 2, f: 0 }], hand: [2, 5], tag: 'Slide +1' },
          ],
        },
      },
    };

    let activeCase = 'asturias';
    let activeSolver = 'viterbi';
    let activeStep = 0;
    let timers = [];

    function stopSeq() {
      timers.forEach((id) => clearTimeout(id));
      timers = [];
      playBtn.textContent = 'Play';
      playBtn.classList.remove('is-gold');
    }
    stopBioPlayback = stopSeq;

    function placeHand(stepObj, tone) {
      const [fStart, fEnd] = stepObj.hand;
      const c1 = fretEl.querySelector(`.pres-mf-cell[data-gstr="1"][data-fret="${fStart}"]`);
      const c2 = fretEl.querySelector(`.pres-mf-cell[data-gstr="1"][data-fret="${fEnd}"]`);
      const cBot = fretEl.querySelector(`.pres-mf-cell[data-gstr="6"][data-fret="${fStart}"]`);
      if (!c1 || !c2 || !cBot || fretEl.offsetWidth === 0) {
        handBox.style.opacity = '0';
        return;
      }
      const wrapRect = handBox.parentElement.getBoundingClientRect();
      const c1Rect = c1.getBoundingClientRect();
      const c2Rect = c2.getBoundingClientRect();
      const cBotRect = cBot.getBoundingClientRect();

      handBox.style.opacity = '1';
      handBox.className = `pres-hand-box ${tone}`;
      handBox.style.left = `${(c1Rect.left - wrapRect.left + 2).toFixed(1)}px`;
      handBox.style.width = `${Math.max(28, c2Rect.right - c1Rect.left - 4).toFixed(1)}px`;
      handBox.style.top = `${(c1Rect.top - wrapRect.top - 2).toFixed(1)}px`;
      handBox.style.height = `${Math.max(60, cBotRect.bottom - c1Rect.top + 4).toFixed(1)}px`;
      handTag.textContent = stepObj.tag;
    }

    refreshHandBox = () => {
      const scen = CASES[activeCase][activeSolver];
      placeHand(scen.steps[activeStep] || scen.steps[0], scen.tone);
    };

    function render(playAudio = false) {
      const cfg = CASES[activeCase];
      const scen = cfg[activeSolver];
      if (activeStep >= scen.steps.length) activeStep = 0;
      const st = scen.steps[activeStep];

      travelNum.textContent = scen.travel;
      travelNum.className = `pres-stat-num ${scen.tone === 'is-sage' ? 'is-sage' : 'is-terra'}`;
      travelLabel.textContent = scen.travelLabel;
      benchNum.textContent = scen.bench;
      benchNum.className = `pres-stat-num ${scen.tone === 'is-sage' ? 'is-gold' : 'is-terra'}`;
      benchLabel.textContent = scen.benchLabel;

      const posSet = new Set(st.pos.map((p) => `${p.g}:${p.f}`));
      fretEl.querySelectorAll('.pres-mf-dot').forEach((dot) => {
        const cell = dot.parentElement;
        const key = `${cell.dataset.gstr}:${cell.dataset.fret}`;
        dot.classList.remove('is-sage', 'is-terra', 'is-open-ring');
        dot.textContent = '';
        if (posSet.has(key)) {
          dot.classList.add(scen.tone);
          if (Number(cell.dataset.fret) === 0) dot.classList.add('is-open-ring');
          dot.textContent = `f${cell.dataset.fret}`;
        }
      });

      placeHand(st, scen.tone);
      requestAnimationFrame(() => placeHand(st, scen.tone));

      if (playAudio) {
        strum(st.pos, activeCase === 'asturias' ? 0.65 : 1.25);
      }
    }

    solverGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-bio-solver]');
      if (!btn) return;
      stopSeq();
      activeSolver = btn.dataset.bioSolver;
      solverGroup.querySelectorAll('.pres-pill').forEach((b) => b.classList.remove('is-sage', 'is-terra'));
      btn.classList.add(activeSolver === 'viterbi' ? 'is-sage' : 'is-terra');
      render(true);
    });

    caseGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-bio-case]');
      if (!btn) return;
      stopSeq();
      activeCase = btn.dataset.bioCase;
      activeStep = 0;
      caseGroup.querySelectorAll('.pres-pill').forEach((b) => b.classList.remove('is-gold'));
      btn.classList.add('is-gold');
      render(true);
    });

    playBtn.addEventListener('click', () => {
      if (timers.length) {
        stopSeq();
        return;
      }
      const cfg = CASES[activeCase];
      const scen = cfg[activeSolver];
      playBtn.textContent = 'Stop';
      playBtn.classList.add('is-gold');
      scen.steps.forEach((_, idx) => {
        const id = setTimeout(() => {
          activeStep = idx;
          render(true);
          if (idx === scen.steps.length - 1) {
            timers.push(setTimeout(stopSeq, cfg.tempoMs));
          }
        }, idx * cfg.tempoMs);
        timers.push(id);
      });
    });

    buildVisualFretboard(fretEl, (gStr, fret) => pluck(gStr, fret, 0, 1.2));
    render(false);
  }

  function toggleFullscreen() {
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }

  function syncFullscreenUi() {
    const fsBtn = document.getElementById('presFullscreenBtn');
    const fsIcon = document.getElementById('presFsIcon');
    const fsLabel = document.getElementById('presFsLabel');
    if (!fsBtn || !fsIcon || !fsLabel) return;
    const isFs = Boolean(document.fullscreenElement);
    fsBtn.classList.toggle('is-active', isFs);
    fsBtn.setAttribute('aria-pressed', String(isFs));
    fsIcon.innerHTML = isFs ? COMPRESS_ICON_SVG : EXPAND_ICON_SVG;
    fsLabel.textContent = isFs ? 'Exit' : 'Fullscreen';
    if (!overlayEl.hidden && currentSlide === 5) {
      refreshHandBox();
      requestAnimationFrame(() => refreshHandBox());
    }
  }

  function goToSlide(idx, opts = {}) {
    const clamped = Math.max(1, Math.min(TOTAL_SLIDES, idx));
    stopBioPlayback();
    if (opts.stopAudio !== false) stopAudio();

    currentSlide = clamped;
    overlayEl.querySelectorAll('.pres-slide').forEach((s) => {
      s.hidden = Number(s.dataset.presSlide) !== clamped;
    });
    overlayEl.querySelectorAll('.pres-dot').forEach((d) => {
      d.classList.toggle('is-active', Number(d.dataset.presDot) === clamped);
    });
    document.getElementById('presPagerNum').textContent = `${clamped} / ${TOTAL_SLIDES}`;
    document.getElementById('presPrevBtn').disabled = clamped === 1;
    document.getElementById('presNextBtn').disabled = clamped === TOTAL_SLIDES;

    if (clamped === 5) {
      refreshHandBox();
      requestAnimationFrame(() => refreshHandBox());
    }
  }

  function openPresentation(slideIdx = 1) {
    app?.stopPlayback?.();
    overlayEl.hidden = false;
    goToSlide(slideIdx, { stopAudio: false });
    syncFullscreenUi();
  }

  function closePresentation() {
    stopBioPlayback();
    stopAudio();
    overlayEl.hidden = true;
  }

  buildOverlayMarkup();
  initProblemWidget();
  initBiomechWidget();

  const soundBtn = document.getElementById('presSoundBtn');
  soundBtn.addEventListener('click', () => {
    soundEnabled = !soundEnabled;
    if (!soundEnabled) stopAudio();
    soundBtn.classList.toggle('is-active', soundEnabled);
    soundBtn.setAttribute('aria-pressed', String(soundEnabled));
  });

  document.getElementById('presFullscreenBtn').addEventListener('click', toggleFullscreen);
  document.addEventListener('fullscreenchange', syncFullscreenUi);

  document.getElementById('presCloseBtn').addEventListener('click', closePresentation);
  document.getElementById('presEnterStudioBtn').addEventListener('click', closePresentation);
  document.getElementById('presStartBtn').addEventListener('click', () => goToSlide(2));
  document.getElementById('presPrevBtn').addEventListener('click', () => goToSlide(currentSlide - 1));
  document.getElementById('presNextBtn').addEventListener('click', () => goToSlide(currentSlide + 1));

  overlayEl.querySelectorAll('.pres-dot').forEach((dot) => {
    dot.addEventListener('click', () => goToSlide(Number(dot.dataset.presDot)));
  });

  enterBtn.addEventListener('click', () => openPresentation(1));

  window.addEventListener('keydown', (e) => {
    if (overlayEl.hidden) return;
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.target.isContentEditable) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopImmediatePropagation();
      closePresentation();
    } else if (e.key === 'ArrowRight' || e.key === 'PageDown') {
      e.preventDefault();
      goToSlide(currentSlide + 1);
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault();
      goToSlide(currentSlide - 1);
    } else if (e.key >= '1' && e.key <= '6') {
      e.preventDefault();
      goToSlide(Number(e.key));
    } else if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      soundBtn.click();
    } else if (e.key === 'f' || e.key === 'F') {
      e.preventDefault();
      toggleFullscreen();
    }
  });

  window.addEventListener('resize', () => {
    if (!overlayEl.hidden && currentSlide === 5) {
      refreshHandBox();
    }
  });

  const params = new URLSearchParams(window.location.search);
  if (params.get('presentation') === '1') {
    openPresentation(1);
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initPresentation);
} else {
  initPresentation();
}
