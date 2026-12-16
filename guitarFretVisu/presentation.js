const STANDARD_TUNING = [40, 45, 50, 55, 59, 64]; // E2, A2, D3, G3, B3, E4
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

const SLIDE_META = [
  { id: 0, stage: 'cover', hash: '#accueil' },
  { id: 1, stage: 'chapter', hash: '#corde-6' },
  { id: 2, stage: 'chapter', hash: '#corde-5' },
  { id: 3, stage: 'chapter', hash: '#corde-4' },
  { id: 4, stage: 'chapter', hash: '#corde-3' },
  { id: 5, stage: 'chapter', hash: '#corde-2' },
  { id: 6, stage: 'live', hash: '#corde-1' },
];

const PRESENTER_NOTES = [
  {
    title: 'Accueil — Le manche tactile',
    timing: '0:00 – 0:45',
    bullets: [
      'Posez le constat simple : sur un piano, une note égale une touche. Sur une guitare, le musicien choisit parmi plusieurs cordes et positions.',
      'Grattez deux ou trois cordes à l’écran : le support lui-même sonne comme un instrument.',
      'Chaque corde vous emmène des cordes graves (le problème et l’IA) jusqu’à la chanterelle (le Studio en direct).',
    ],
    cue: 'Cliquez « Gratter et commencer » ou touchez directement la corde E.',
    planB: 'Sans sortie audio dans la salle, coupez le synthé avec M.',
  },
  {
    title: 'Corde E — Le problème',
    timing: '0:45 – 2:00',
    bullets: [
      'Un Mi4 correspond à une seule touche blanche sur le clavier, mais à 4 cases sur 15 frettes (et 5 jusqu’à la case 19).',
      'Sur un morceau de 100 temps, le nombre d’enchaînements possibles dépasse 10⁶⁰.',
      'Le rôle du solveur est de trouver le chemin humain le plus fluide.',
    ],
    cue: 'Basculez entre Mi4, Sol3 et Accord Do, puis cliquez sur deux cases du manche.',
    planB: 'Les compteurs se mettent à jour instantanément même sans audio.',
  },
  {
    title: 'Corde A — Écouter l’audio',
    timing: '2:00 – 3:30',
    bullets: [
      'On sépare strictement la perception musicale de l’arrangement sur le manche.',
      'Demucs isole la guitare du groupe (0,57 Go VRAM), puis guitar_gaps (0,938 F1) ou guitar_fl (0,904 F1) extrait les notes fidèles.',
      'En duo rythmique + solo, parts.py trie 87 % des notes correctement.',
    ],
    cue: 'Cliquez sur les 4 étapes horizontales et basculez Audio / MIDI.',
    planB: 'Si le serveur n’est pas lancé, seule la pastille de statut l’indique discrètement.',
  },
  {
    title: 'Corde D — Penser comme une main',
    timing: '3:30 – 5:15',
    bullets: [
      'Sur Asturias, l’ancien modèle ramenait virtuellement la main en case 0 à chaque Si à vide (57 cases de saut imaginaire, 796 erreurs sur le morceau).',
      'Avec hand_states, la main reste posée en position VII (cases 7 à 10) pendant que la corde à vide résonne : zéro saut.',
      'Sur Do–Lam–Fa–Sol, Viterbi conserve jusqu’à 3 doigts pivots entre accords.',
    ],
    cue: 'Comparez « Sans modèle de main » puis « Viterbi + main fixe » sur Asturias et cliquez « Écouter ».',
    planB: 'Avancez note par note avec les pastilles au-dessus du manche.',
  },
  {
    title: 'Corde G — Le piège du timbre',
    timing: '5:15 – 6:45',
    bullets: [
      'L’ergonomie seule ne suffit pas : le classifieur CQT écoute les 5 premières trames et ajoute −5 log P au solveur.',
      'Sur folk métal, la bonne corde grimpe de 68,9 % à 90,2 % (tab_f1 0,816).',
      'Sur classique nylon, ce modèle métal chute à 47,7 % : on l’a donc séparé en deux profils, avec un modèle de main appris sur 400 tablatures classtab.org.',
    ],
    cue: 'Passez de « Folk (métal) » à « Classique (nylon) » pour montrer l’inversion nette.',
    planB: 'Le contraste rouge / émeraude porte l’argument sans autre commentaire.',
  },
  {
    title: 'Corde B — Les résultats',
    timing: '6:45 – 8:00',
    bullets: [
      'Tout est mesuré sur guitaristes et compositeurs absents de l’entraînement.',
      'Le tab_f1 bout en bout sur GuitarSet a plus que doublé (0,302 → 0,816) ; Écossaise atteint 100 % et classtab test 86,2 %.',
      'Côté navigateur temps réel, YIN + Matching Pursuit atteint 97 % sur notes seules en 83 ms.',
    ],
    cue: 'Basculez entre « Pipeline IA » et « Micro temps réel » avant d’ouvrir le live.',
    planB: 'Passez vite si vous voulez garder 3 minutes pour la démo en direct.',
  },
  {
    title: 'Corde e — Démo live',
    timing: '8:00 – 10:00',
    bullets: [
      'Le Studio complet s’affiche sans intermédiaire : lancez Super Mario Bros avec Lire.',
      'Importez un MP3/MIDI ou cliquez sur Enregistrer pour capter votre guitare au micro.',
      'Terminez sur S’entraîner (mode Guitar Hero) en jouant au micro ou au clic sur le manche.',
    ],
    cue: 'Utilisez directement les boutons natifs du Studio en haut (Importer, Enregistrer) et en bas (Lire, S’entraîner).',
    planB: 'Sans guitare ni micro : cliquez sur les cases du manche en mode S’entraîner pour déclencher les validations.',
  },
];

let currentSlide = 0;
let soundEnabled = true;
let audioCtx = null;
const activeVoices = new Set();

function getAudioContext() {
  if (!audioCtx) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctor();
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function stopAllAudio() {
  if (!audioCtx) return;
  const now = audioCtx.currentTime;
  for (const voice of activeVoices) {
    try {
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setTargetAtTime(0.0001, now, 0.015);
      voice.source.stop(now + 0.08);
    } catch (_) {
      // voix déjà arrêtée
    }
  }
  activeVoices.clear();
}

function pluck(guitarString, fret, delaySec = 0, durationSec = 1.5) {
  if (!soundEnabled) return;
  const pyIdx = 6 - Number(guitarString);
  if (pyIdx < 0 || pyIdx > 5) return;

  const midi = STANDARD_TUNING[pyIdx] + Number(fret);
  const frequency = 440 * Math.pow(2, (midi - 69) / 12);

  const ctx = getAudioContext();
  const sampleRate = ctx.sampleRate;
  const ringSec = Math.min(2.6, Math.max(0.25, durationSec) + 0.25);
  const totalSamples = Math.floor(sampleRate * ringSec);
  const periodSamples = Math.max(2, Math.round(sampleRate / frequency));

  const buffer = ctx.createBuffer(1, totalSamples, sampleRate);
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
    const nextIdx = (idx + 1) % periodSamples;
    const sample = ring[idx];
    data[i] = sample * 0.32;
    ring[idx] = ((sample + ring[nextIdx]) * 0.5) * damping;
    idx = nextIdx;
  }

  const source = ctx.createBufferSource();
  source.buffer = buffer;

  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 2800;

  const gain = ctx.createGain();
  const startTime = ctx.currentTime + Math.max(0, delaySec);
  const releaseAt = startTime + Math.max(0.1, durationSec);
  gain.gain.setValueAtTime(0.78, startTime);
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

function strum(positions, durationSec = 1.55) {
  if (!Array.isArray(positions) || !positions.length) return;
  const sorted = positions.slice().sort((a, b) => b.g - a.g);
  const spacing = sorted.length > 2 ? 0.015 : 0;
  sorted.forEach((p, idx) => pluck(p.g, p.f, idx * spacing, durationSec));
}

/* ============================================================================
 * 1. NAVIGATION & NOTES PRÉSENTATEUR
 * ============================================================================ */

const slideEls = Array.from(document.querySelectorAll('.slide'));
const coverRows = Array.from(document.querySelectorAll('.cover-string-row'));
const railPegs = Array.from(document.querySelectorAll('.rail-peg'));
const soundBtns = Array.from(document.querySelectorAll('[data-sound-toggle]'));
const notesBtns = Array.from(document.querySelectorAll('[data-notes-toggle]'));
const fullscreenBtns = Array.from(document.querySelectorAll('[data-fullscreen-toggle]'));
const prevSlideBtn = document.getElementById('prevSlideBtn');
const nextSlideBtn = document.getElementById('nextSlideBtn');
const pagerCount = document.getElementById('pagerCount');
const notesDrawer = document.getElementById('presenterNotesDrawer');
const notesBackdrop = document.getElementById('notesBackdrop');

let stopBiomechSequence = () => {};
let refreshHandBox = () => {};
let ensureStudioLoaded = () => {};
let stopStudioPlayback = () => {};

function renderNotes(idx) {
  const info = PRESENTER_NOTES[idx] || PRESENTER_NOTES[0];
  document.getElementById('notesTitle').textContent = info.title;
  document.getElementById('notesTiming').textContent = info.timing;
  const ul = document.getElementById('notesBullets');
  ul.innerHTML = '';
  for (const item of info.bullets) {
    const li = document.createElement('li');
    li.textContent = item;
    ul.appendChild(li);
  }
  document.getElementById('notesCue').textContent = info.cue;
  document.getElementById('notesPlanB').textContent = info.planB;
}

function setNotesOpen(open) {
  notesDrawer.hidden = !open;
  notesBackdrop.hidden = !open;
  notesBtns.forEach((b) => {
    b.classList.toggle('is-active', open);
    b.setAttribute('aria-expanded', String(open));
  });
}

function animateCoverString(slideIdx) {
  const row = coverRows.find((r) => Number(r.dataset.goSlide) === slideIdx);
  if (!row) return;
  row.classList.remove('is-plucked');
  void row.offsetWidth;
  row.classList.add('is-plucked');
  setTimeout(() => row.classList.remove('is-plucked'), 500);
}

function goToSlide(idx, opts = {}) {
  const clamped = Math.max(0, Math.min(SLIDE_META.length - 1, idx));
  if (currentSlide === 6 && clamped !== 6) {
    stopStudioPlayback();
  }
  stopBiomechSequence();
  if (opts.stopAudio !== false) {
    stopAllAudio();
  }

  currentSlide = clamped;
  const meta = SLIDE_META[clamped];
  document.body.dataset.stage = meta.stage;

  slideEls.forEach((el) => {
    el.hidden = Number(el.dataset.slide) !== clamped;
  });

  railPegs.forEach((peg) => {
    const isCurrent = Number(peg.dataset.goSlide) === clamped;
    peg.classList.toggle('is-active', isCurrent);
    peg.setAttribute('aria-current', isCurrent ? 'step' : 'false');
  });

  if (clamped >= 1 && clamped <= 5) {
    pagerCount.textContent = `${clamped} / 6`;
  }

  if (window.location.hash !== meta.hash) {
    history.replaceState(null, '', meta.hash);
  }

  renderNotes(clamped);

  if (opts.pluckString && clamped >= 1 && clamped <= 6) {
    const gStr = 7 - clamped;
    pluck(gStr, 0, 0, 1.35);
    animateCoverString(clamped);
  }

  if (clamped === 3) {
    refreshHandBox();
    requestAnimationFrame(() => refreshHandBox());
  }
  if (clamped === 6) {
    ensureStudioLoaded();
  }
}

/* ============================================================================
 * 2. MINI-MANCHE COMMUN (0..15)
 * ============================================================================ */

function buildMiniFretboard(containerEl, maxFret = 15, onCellClick = null) {
  containerEl.innerHTML = '';
  const cols = ['46px', '38px'];
  for (let f = 1; f <= maxFret; f++) {
    const ratio = (1.32 - (f - 1) * 0.032).toFixed(3);
    cols.push(`${ratio}fr`);
  }
  containerEl.style.gridTemplateColumns = cols.join(' ');

  const corner = document.createElement('div');
  corner.className = 'mf-head';
  containerEl.appendChild(corner);

  for (let f = 0; f <= maxFret; f++) {
    const h = document.createElement('div');
    h.className = 'mf-head' + ([3, 5, 7, 9, 12, 15].includes(f) ? ' inlay' : '');
    h.textContent = String(f);
    containerEl.appendChild(h);
  }

  const thicknesses = ['1.4px', '1.8px', '2.3px', '2.9px', '3.5px', '4.2px'];

  for (let gStr = 1; gStr <= 6; gStr++) {
    const openMidi = STANDARD_TUNING[6 - gStr];

    const label = document.createElement('div');
    label.className = 'mf-str-name';
    label.textContent = `${NOTE_NAMES[openMidi % 12]}${Math.floor(openMidi / 12) - 1}`;
    containerEl.appendChild(label);

    for (let f = 0; f <= maxFret; f++) {
      const cell = document.createElement('div');
      cell.className = 'mf-cell' + (f === 0 ? ' is-open' : '');
      cell.dataset.gstr = String(gStr);
      cell.dataset.fret = String(f);
      cell.style.setProperty('--mf-thick', thicknesses[gStr - 1]);

      if ([3, 5, 7, 9, 15].includes(f) && gStr === 3) {
        const inlay = document.createElement('span');
        inlay.className = 'mf-inlay';
        inlay.style.bottom = '-4px';
        cell.appendChild(inlay);
      }
      if (f === 12 && (gStr === 2 || gStr === 5)) {
        const inlay = document.createElement('span');
        inlay.className = 'mf-inlay';
        inlay.style.bottom = '-4px';
        cell.appendChild(inlay);
      }

      const dot = document.createElement('span');
      dot.className = 'mf-dot';
      dot.dataset.midi = String(openMidi + f);
      cell.appendChild(dot);

      cell.addEventListener('click', () => {
        if (onCellClick) onCellClick(gStr, f, openMidi + f);
        else pluck(gStr, f, 0, 1.3);
      });

      containerEl.appendChild(cell);
    }
  }
}

/* ============================================================================
 * 3. CHAPITRE 1 — UNE NOTE. CINQ ENDROITS.
 * ============================================================================ */

function initRedundancyDemo() {
  const pianoSvg = document.getElementById('pianoSvg');
  const fretEl = document.getElementById('redundancyFretboard');
  const presetsEl = document.getElementById('redundancyPresets');
  const statPianoNum = document.getElementById('statPianoNum');
  const statPianoLabel = document.getElementById('statPianoLabel');
  const statGuitarNum = document.getElementById('statGuitarNum');
  const statGuitarLabel = document.getElementById('statGuitarLabel');
  const statPathsNum = document.getElementById('statPathsNum');

  const PRESETS = {
    E4: { pitches: [64] },
    G3: { pitches: [55] },
    Cmaj: { pitches: [48, 52, 55, 60, 64] },
  };

  let selectedPitches = new Set([64]);

  function countOnFretboard(midi, maxFret) {
    let n = 0;
    for (let gStr = 1; gStr <= 6; gStr++) {
      const f = midi - STANDARD_TUNING[6 - gStr];
      if (f >= 0 && f <= maxFret) n++;
    }
    return n;
  }

  function renderPiano() {
    pianoSvg.innerHTML = '';
    const whiteMidis = [];
    for (let m = 48; m <= 76; m++) {
      if (![1, 3, 6, 8, 10].includes(m % 12)) whiteMidis.push(m);
    }
    const wWidth = 640 / whiteMidis.length;
    const whitePos = new Map();

    whiteMidis.forEach((midi, idx) => {
      const x = idx * wWidth;
      whitePos.set(midi, x);
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', x.toFixed(2));
      rect.setAttribute('y', '0');
      rect.setAttribute('width', wWidth.toFixed(2));
      rect.setAttribute('height', '94');
      rect.setAttribute('rx', '3');
      rect.dataset.midi = String(midi);
      rect.classList.add('piano-key', 'white');
      rect.addEventListener('click', () => selectSinglePitch(midi));
      pianoSvg.appendChild(rect);
    });

    for (let m = 48; m <= 76; m++) {
      if (![1, 3, 6, 8, 10].includes(m % 12)) continue;
      const prevX = whitePos.get(m - 1);
      if (prevX === undefined) continue;
      const bWidth = wWidth * 0.62;
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', (prevX + wWidth - bWidth / 2).toFixed(2));
      rect.setAttribute('y', '0');
      rect.setAttribute('width', bWidth.toFixed(2));
      rect.setAttribute('height', '58');
      rect.setAttribute('rx', '2');
      rect.dataset.midi = String(m);
      rect.classList.add('piano-key', 'black');
      rect.addEventListener('click', () => selectSinglePitch(m));
      pianoSvg.appendChild(rect);
    }
  }

  function updateView(playAudio = false) {
    pianoSvg.querySelectorAll('.piano-key').forEach((key) => {
      key.classList.toggle('is-selected', selectedPitches.has(Number(key.dataset.midi)));
    });

    let count15 = 0;
    let firstHit = null;
    fretEl.querySelectorAll('.mf-dot').forEach((dot) => {
      const cell = dot.parentElement;
      const midi = Number(dot.dataset.midi);
      const hit = selectedPitches.has(midi);
      dot.classList.remove('is-amber', 'is-open-ring');
      dot.textContent = '';
      if (hit) {
        count15++;
        dot.classList.add('is-amber');
        if (Number(cell.dataset.fret) === 0) dot.classList.add('is-open-ring');
        dot.textContent = `c${cell.dataset.fret}`;
        if (!firstHit) {
          firstHit = { g: Number(cell.dataset.gstr), f: Number(cell.dataset.fret) };
        }
      }
    });

    const pitchArr = Array.from(selectedPitches).sort((a, b) => a - b);
    if (pitchArr.length === 1) {
      const count19 = countOnFretboard(pitchArr[0], 19);
      statPianoNum.textContent = '1';
      statPianoLabel.textContent = 'touche piano';
      statGuitarNum.textContent = `${count15} sur 15`;
      statGuitarLabel.textContent = `cases guitare (${count19} sur 19)`;
      statPathsNum.textContent = count15 >= 4 ? '> 10⁶⁰' : `~${count15}¹⁰⁰`;
      if (playAudio && firstHit) {
        pluck(firstHit.g, firstHit.f, 0, 1.35);
      }
    } else {
      statPianoNum.textContent = '1';
      statPianoLabel.textContent = 'position piano';
      statGuitarNum.textContent = `${count15} cases`;
      statGuitarLabel.textContent = 'emplacements candidats';
      statPathsNum.textContent = '> 10⁸⁴';
      if (playAudio) {
        strum([
          { g: 5, f: 3 },
          { g: 4, f: 2 },
          { g: 3, f: 0 },
          { g: 2, f: 1 },
          { g: 1, f: 0 },
        ]);
      }
    }
  }

  function selectSinglePitch(midi) {
    presetsEl.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    selectedPitches = new Set([midi]);
    updateView(true);
  }

  presetsEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-preset]');
    if (!btn) return;
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    presetsEl.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    selectedPitches = new Set(preset.pitches);
    updateView(true);
  });

  renderPiano();
  buildMiniFretboard(fretEl, 15, (gStr, fret, midi) => {
    pluck(gStr, fret, 0, 1.3);
    if (!selectedPitches.has(midi)) {
      presetsEl.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
      selectedPitches = new Set([midi]);
      updateView(false);
    }
  });
  updateView(false);
}

/* ============================================================================
 * 4. CHAPITRE 2 — ÉCOUTER AVANT DE PLACER LES DOIGTS
 * ============================================================================ */

function initPipelineDemo() {
  const modeGroup = document.getElementById('pipelineModeGroup');
  const railEl = document.getElementById('timelineRail');
  const modEl = document.getElementById('timelineModule');
  const descEl = document.getElementById('timelineDesc');
  const metricEl = document.getElementById('timelineMetric');
  const dotEl = document.getElementById('serverStatusDot');
  const textEl = document.getElementById('serverStatusText');

  const STEPS = {
    audio: [
      {
        label: '1. Source',
        module: 'demucs_separator.py',
        desc: 'Détecte automatiquement guitare seule ou groupe complet, et réutilise le cache disque.',
        metric: '2e lancement quasi instantané',
      },
      {
        label: '2. Demucs',
        module: 'demucs_separator.py',
        desc: 'Isole la piste guitare sur GPU par segments pour éviter toute saturation mémoire.',
        metric: '0,57 Go VRAM (morceau de 5 min 47)',
      },
      {
        label: '3. Transcription HR',
        module: 'hr_transcriber.py',
        desc: 'Modèles guitare spécialisés : guitar_gaps en classique nylon et guitar_fl en folk métal.',
        metric: '93,8 % F1 sur GAPS',
      },
      {
        label: '4. Notes et duo',
        module: 'parts.py',
        desc: 'Enregistre les notes fidèles et trie les deux guitares quand solo et rythmique jouent ensemble.',
        metric: '87 % des notes bien triées',
      },
    ],
    midi: [
      {
        label: '1. Lecture MIDI',
        module: 'midi_parser.py',
        desc: 'Décode pistes, note-off et horodatage SMPTE sans aucune dépendance externe.',
        metric: 'Parseur autonome',
      },
      {
        label: '2. Grille de temps',
        module: 'rhythm.py',
        desc: 'Extrait la carte des tempos et signatures pour écrire mesures, triolets et silences.',
        metric: 'Rythme exact MusicXML',
      },
      {
        label: '3. Tranches 50 ms',
        module: 'arrangement.py',
        desc: 'Regroupe les attaques simultanées sans fusionner les notes mélodiques rapides.',
        metric: 'Adaptation Facile / Normal / Expert',
      },
      {
        label: '4. Export commun',
        module: 'pipeline.py',
        desc: 'Le terminal et le serveur web partagent le même pipeline pour garantir un résultat identique.',
        metric: 'JSON, ASCII et MusicXML',
      },
    ],
  };

  let mode = 'audio';
  let activeIdx = 0;

  function render() {
    const items = STEPS[mode];
    railEl.innerHTML = '';
    items.forEach((it, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'timeline-node' + (idx === activeIdx ? ' active' : '');
      btn.textContent = it.label;
      btn.addEventListener('click', () => {
        activeIdx = idx;
        render();
      });
      railEl.appendChild(btn);
    });

    const cur = items[activeIdx] || items[0];
    modEl.textContent = cur.module;
    descEl.textContent = cur.desc;
    metricEl.textContent = cur.metric;
  }

  modeGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-pipe-mode]');
    if (!btn) return;
    mode = btn.dataset.pipeMode;
    activeIdx = 0;
    modeGroup.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    render();
  });

  async function probeServer() {
    if (!window.location.protocol.startsWith('http')) {
      dotEl.className = 'status-dot is-down';
      textEl.textContent = 'Mode fichier local';
      return;
    }
    try {
      const res = await fetch('/api/progress?job=pres_ping');
      if (res.status === 404 || res.ok) {
        dotEl.className = 'status-dot is-up';
        textEl.textContent = 'Serveur prêt';
      } else {
        throw new Error(String(res.status));
      }
    } catch (_) {
      dotEl.className = 'status-dot is-down';
      textEl.textContent = 'Serveur hors ligne';
    }
  }

  render();
  probeServer();
}

/* ============================================================================
 * 5. CHAPITRE 3 — LA MAIN QUI NE SE TÉLÉPORTE PLUS
 * ============================================================================ */

function initBiomechDemo() {
  const solverGroup = document.getElementById('biomechSolverGroup');
  const caseGroup = document.getElementById('biomechCaseGroup');
  const playBtn = document.getElementById('biomechPlayBtn');
  const stepsEl = document.getElementById('biomechSteps');
  const fretEl = document.getElementById('biomechFretboard');
  const handBox = document.getElementById('biomechHandBox');
  const handTag = document.getElementById('biomechHandTag');
  const travelNum = document.getElementById('bmTravelNum');
  const travelLabel = document.getElementById('bmTravelLabel');
  const extraNum = document.getElementById('bmExtraNum');
  const extraLabel = document.getElementById('bmExtraLabel');

  const CASES = {
    asturias: {
      tempoMs: 310,
      naive: {
        tone: 'is-danger',
        travel: '57 cases',
        travelLabel: 'trajet virtuel',
        extra: '796',
        extraLabel: 'erreurs liées aux cordes à vide',
        steps: [
          { label: 'Mi3', pos: [{ g: 5, f: 7 }], hand: [7, 10], tag: 'Case 7' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Téléportation case 0' },
          { label: 'Fa3', pos: [{ g: 5, f: 8 }], hand: [8, 11], tag: 'Saut +8' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Téléportation case 0' },
          { label: 'Sol3', pos: [{ g: 5, f: 10 }], hand: [10, 13], tag: 'Saut +10' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Téléportation case 0' },
          { label: 'La3', pos: [{ g: 4, f: 7 }], hand: [7, 10], tag: 'Saut +7' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [0, 0], tag: 'Téléportation case 0' },
        ],
      },
      viterbi: {
        tone: 'is-ok',
        travel: '0 case',
        travelLabel: 'déplacement réel',
        extra: 'Position VII',
        extraLabel: 'main ancrée pendant le Si à vide',
        steps: [
          { label: 'Mi3', pos: [{ g: 5, f: 7 }], hand: [7, 10], tag: 'Position VII' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Vide, main VII' },
          { label: 'Fa3', pos: [{ g: 5, f: 8 }], hand: [7, 10], tag: 'Position VII' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Vide, main VII' },
          { label: 'Sol3', pos: [{ g: 5, f: 10 }], hand: [7, 10], tag: 'Position VII' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Vide, main VII' },
          { label: 'La3', pos: [{ g: 4, f: 7 }], hand: [7, 10], tag: 'Position VII' },
          { label: 'Si3', pos: [{ g: 2, f: 0 }], hand: [7, 10], tag: 'Vide, main VII' },
        ],
      },
    },
    progression: {
      tempoMs: 760,
      naive: {
        tone: 'is-danger',
        travel: '5 cases',
        travelLabel: 'trajet cumulé',
        extra: '1 doigt',
        extraLabel: 'pivot conservé',
        steps: [
          { label: 'Do', pos: [{ g: 6, f: 8 }, { g: 5, f: 7 }, { g: 4, f: 5 }, { g: 3, f: 5 }, { g: 2, f: 5 }], hand: [5, 8], tag: 'Cases 5–8' },
          { label: 'Lam', pos: [{ g: 5, f: 0 }, { g: 4, f: 2 }, { g: 3, f: 2 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: 'Saut −4 cases' },
          { label: 'Fa', pos: [{ g: 6, f: 1 }, { g: 5, f: 3 }, { g: 4, f: 3 }, { g: 3, f: 2 }, { g: 2, f: 1 }], hand: [1, 4], tag: 'Barré case 1' },
          { label: 'Sol', pos: [{ g: 6, f: 3 }, { g: 5, f: 2 }, { g: 4, f: 0 }, { g: 3, f: 0 }, { g: 2, f: 0 }], hand: [2, 5], tag: 'Glissement +1' },
        ],
      },
      viterbi: {
        tone: 'is-ok',
        travel: '1 case',
        travelLabel: 'trajet cumulé',
        extra: '3 doigts pivots',
        extraLabel: 'conservés entre accords',
        steps: [
          { label: 'Do', pos: [{ g: 5, f: 3 }, { g: 4, f: 2 }, { g: 3, f: 0 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: 'Position I' },
          { label: 'Lam', pos: [{ g: 5, f: 0 }, { g: 4, f: 2 }, { g: 3, f: 2 }, { g: 2, f: 1 }, { g: 1, f: 0 }], hand: [1, 4], tag: '2 doigts pivots' },
          { label: 'Fa', pos: [{ g: 6, f: 1 }, { g: 5, f: 3 }, { g: 4, f: 3 }, { g: 3, f: 2 }, { g: 2, f: 1 }], hand: [1, 4], tag: '1 doigt pivot' },
          { label: 'Sol', pos: [{ g: 6, f: 3 }, { g: 5, f: 2 }, { g: 4, f: 0 }, { g: 3, f: 0 }, { g: 2, f: 0 }], hand: [2, 5], tag: 'Glissement +1' },
        ],
      },
    },
  };

  let activeCase = 'asturias';
  let activeSolver = 'naive';
  let activeStep = 0;
  let seqTimers = [];

  function stopSeq() {
    seqTimers.forEach((id) => clearTimeout(id));
    seqTimers = [];
    playBtn.textContent = 'Écouter';
    playBtn.classList.remove('active');
  }
  stopBiomechSequence = stopSeq;

  function placeHandBox(stepObj, tone) {
    const [fStart, fEnd] = stepObj.hand;
    const startCell = fretEl.querySelector(`.mf-cell[data-gstr="1"][data-fret="${fStart}"]`);
    const endCell = fretEl.querySelector(`.mf-cell[data-gstr="1"][data-fret="${fEnd}"]`);
    if (!startCell || !endCell || fretEl.offsetWidth === 0) {
      handBox.style.opacity = '0';
      return;
    }
    handBox.style.opacity = '1';
    handBox.className = `hand-box ${tone}`;
    handBox.style.left = `${startCell.offsetLeft + 2}px`;
    handBox.style.width = `${Math.max(30, endCell.offsetLeft + endCell.offsetWidth - startCell.offsetLeft - 4)}px`;
    handTag.textContent = stepObj.tag;
  }

  refreshHandBox = () => {
    const scenario = CASES[activeCase][activeSolver];
    placeHandBox(scenario.steps[activeStep] || scenario.steps[0], scenario.tone);
  };

  function render(playAudio = false) {
    const cfg = CASES[activeCase];
    const scenario = cfg[activeSolver];
    if (activeStep >= scenario.steps.length) activeStep = 0;
    const stepObj = scenario.steps[activeStep];

    travelNum.textContent = scenario.travel;
    travelNum.className = `bare-num ${scenario.tone === 'is-ok' ? 'is-ok' : 'is-danger'}`;
    travelLabel.textContent = scenario.travelLabel;
    extraNum.textContent = scenario.extra;
    extraNum.className = `bare-num ${scenario.tone === 'is-ok' ? 'is-ok' : ''}`;
    extraLabel.textContent = scenario.extraLabel;

    stepsEl.innerHTML = '';
    scenario.steps.forEach((st, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'step-pill' + (idx === activeStep ? ' active' : '');
      btn.textContent = `${idx + 1}. ${st.label}`;
      btn.addEventListener('click', () => {
        stopSeq();
        activeStep = idx;
        render(true);
      });
      stepsEl.appendChild(btn);
    });

    const posSet = new Set(stepObj.pos.map((p) => `${p.g}:${p.f}`));
    fretEl.querySelectorAll('.mf-dot').forEach((dot) => {
      const cell = dot.parentElement;
      const key = `${cell.dataset.gstr}:${cell.dataset.fret}`;
      dot.classList.remove('is-ok', 'is-danger', 'is-open-ring');
      dot.textContent = '';
      if (posSet.has(key)) {
        dot.classList.add(scenario.tone);
        if (Number(cell.dataset.fret) === 0) dot.classList.add('is-open-ring');
        dot.textContent = `c${cell.dataset.fret}`;
      }
    });

    requestAnimationFrame(() => placeHandBox(stepObj, scenario.tone));

    if (playAudio) {
      strum(stepObj.pos, activeCase === 'asturias' ? 0.65 : 1.3);
    }
  }

  solverGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-bm-solver]');
    if (!btn) return;
    stopSeq();
    activeSolver = btn.dataset.bmSolver;
    solverGroup.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active-danger', 'active-ok'));
    btn.classList.add(activeSolver === 'viterbi' ? 'active-ok' : 'active-danger');
    render(true);
  });

  caseGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-bm-case]');
    if (!btn) return;
    stopSeq();
    activeCase = btn.dataset.bmCase;
    activeStep = 0;
    caseGroup.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    render(true);
  });

  playBtn.addEventListener('click', () => {
    if (seqTimers.length) {
      stopSeq();
      return;
    }
    const cfg = CASES[activeCase];
    const scenario = cfg[activeSolver];
    playBtn.textContent = 'Arrêter';
    playBtn.classList.add('active');
    scenario.steps.forEach((_, idx) => {
      const id = setTimeout(() => {
        activeStep = idx;
        render(true);
        if (idx === scenario.steps.length - 1) {
          seqTimers.push(setTimeout(stopSeq, cfg.tempoMs));
        }
      }, idx * cfg.tempoMs);
      seqTimers.push(id);
    });
  });

  buildMiniFretboard(fretEl, 15, (gStr, fret) => pluck(gStr, fret, 0, 1.2));
  render(false);
}

/* ============================================================================
 * 6. CHAPITRE 4 — LE SON DEVINE LA CORDE — SAUF SUR NYLON
 * ============================================================================ */

function initAcousticDemo() {
  const groupEl = document.getElementById('profileGroup');
  const beforeEl = document.getElementById('profileBefore');
  const afterEl = document.getElementById('profileAfter');
  const captionEl = document.getElementById('profileCaption');
  const secondaryEl = document.getElementById('profileSecondary');
  const cqtEl = document.getElementById('cqtList');

  const CQT_STRINGS = [
    { name: 'e4 (case 0)', pct: 9, tone: 'is-muted' },
    { name: 'B3 (case 5)', pct: 78, tone: 'is-emerald' },
    { name: 'G3 (case 9)', pct: 11, tone: 'is-muted' },
    { name: 'D3 (case 14)', pct: 2, tone: 'is-muted' },
    { name: 'A2 (case 19)', pct: 0, tone: 'is-muted' },
    { name: 'E2 (exclue)', pct: 0, tone: 'is-muted', excluded: true },
  ];

  const PROFILES = {
    folk: {
      before: '68,9 %',
      after: '90,2 %',
      afterDanger: false,
      caption: 'Exactitude par corde sur GuitarSet test (joueurs jamais vus) avec le classifieur CQT activé et guitar_fl.',
      secondary: 'Score tablature tab_f1 : 0,600 puis 0,816',
      dimCqt: false,
    },
    classical: {
      before: '61,6 %',
      after: '47,7 %',
      afterDanger: true,
      caption: 'Le modèle appris sur cordes métal dégrade la guitare classique nylon. Il est désactivé sur ce profil.',
      secondary: 'Avec position de main (classtab) : 86,2 % test et 100 % sur Écossaise',
      dimCqt: true,
    },
  };

  function renderCqt() {
    cqtEl.innerHTML = '';
    CQT_STRINGS.forEach((s) => {
      const row = document.createElement('div');
      row.className = 'cqt-row';
      row.innerHTML = `
        <span class="cqt-name">${s.name}</span>
        <div class="bar-rail"><div class="bar-fill ${s.tone}" style="width: ${s.pct}%"></div></div>
        <span class="cqt-pct">${s.excluded ? 'Exclue' : `${s.pct} %`}</span>
      `;
      cqtEl.appendChild(row);
    });
  }

  function renderProfile(key) {
    const p = PROFILES[key];
    beforeEl.textContent = p.before;
    afterEl.textContent = p.after;
    afterEl.classList.toggle('is-danger', p.afterDanger);
    captionEl.textContent = p.caption;
    secondaryEl.textContent = p.secondary;
    cqtEl.classList.toggle('is-dimmed', p.dimCqt);
  }

  groupEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-profile]');
    if (!btn) return;
    groupEl.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    renderProfile(btn.dataset.profile);
  });

  renderCqt();
  renderProfile('folk');
}

/* ============================================================================
 * 7. CHAPITRE 5 — LES RÉSULTATS
 * ============================================================================ */

function initBenchmarksDemo() {
  const groupEl = document.getElementById('benchGroup');
  const stackEl = document.getElementById('benchStack');

  const DATA = {
    pipeline: [
      { label: 'GAPS classique (guitar_gaps, note F1)', pct: 93.8, value: '93,8 %', tone: 'is-emerald' },
      { label: 'GuitarSet folk (tablature tab_f1, contre 30,2 % avant)', pct: 81.6, value: '81,6 %', tone: 'is-emerald' },
      { label: 'Classique (Écossaise / classtab test)', pct: 100.0, value: '100 % / 86,2 %', tone: 'is-amber' },
      { label: 'Séparation deux guitares (parts.py)', pct: 87.0, value: '87,0 %', tone: 'is-amber' },
    ],
    realtime: [
      { label: 'Notes seules (GuitarSet test, 574 notes)', pct: 97.0, value: '97,0 %', tone: 'is-emerald' },
      { label: 'Accords dev (Matching Pursuit 93 ms, contre 39,6 %)', pct: 88.7, value: '88,7 %', tone: 'is-emerald' },
      { label: 'Accords test jamais vu (268 accords)', pct: 77.2, value: '77,2 %', tone: 'is-amber' },
      { label: 'Latence médiane de détection (navigateur)', pct: 18.0, value: '83 ms', tone: 'is-amber' },
    ],
  };

  function render(key) {
    stackEl.innerHTML = '';
    DATA[key].forEach((item) => {
      const row = document.createElement('div');
      row.className = 'bench-item';
      row.innerHTML = `
        <span class="bench-label">${item.label}</span>
        <div class="bar-rail"><div class="bar-fill ${item.tone}" style="width: ${item.pct}%"></div></div>
        <span class="bench-num ${item.tone}">${item.value}</span>
      `;
      stackEl.appendChild(row);
    });
  }

  groupEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-bench]');
    if (!btn) return;
    groupEl.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    render(btn.dataset.bench);
  });

  render('pipeline');
}

/* ============================================================================
 * 8. VUE 6 — DÉMO LIVE (Studio 100dvh)
 * ============================================================================ */

function initLiveStage() {
  const frame = document.getElementById('liveStudioFrame');
  const fallback = document.getElementById('liveFallback');
  let loaded = false;

  ensureStudioLoaded = () => {
    if (!window.location.protocol.startsWith('http')) {
      frame.hidden = true;
      fallback.hidden = false;
      return;
    }
    fallback.hidden = true;
    frame.hidden = false;
    if (!loaded) {
      loaded = true;
      frame.src = 'index.html';
    }
  };

  stopStudioPlayback = () => {
    try {
      frame.contentWindow?.FretboardApp?.stopPlayback?.();
    } catch (_) {
      // ignore
    }
  };
}

/* ============================================================================
 * 9. INITIALISATION & CLAVIER
 * ============================================================================ */

function initNavigation() {
  document.getElementById('railHomeBtn').addEventListener('click', () => {
    goToSlide(0, { pluckString: false });
  });

  document.getElementById('coverStartBtn').addEventListener('click', () => {
    strum([
      { g: 6, f: 0 },
      { g: 5, f: 2 },
      { g: 4, f: 2 },
      { g: 3, f: 1 },
      { g: 2, f: 0 },
      { g: 1, f: 0 },
    ], 1.35);
    goToSlide(1, { pluckString: false, stopAudio: false });
    animateCoverString(1);
  });

  document.getElementById('coverLiveBtn').addEventListener('click', () => {
    goToSlide(6, { pluckString: true });
  });

  coverRows.forEach((row) => {
    row.addEventListener('click', () => {
      goToSlide(Number(row.dataset.goSlide), { pluckString: true });
    });
  });

  railPegs.forEach((peg) => {
    peg.addEventListener('click', () => {
      goToSlide(Number(peg.dataset.goSlide), { pluckString: true });
    });
  });

  prevSlideBtn.addEventListener('click', () => {
    if (currentSlide > 0) goToSlide(currentSlide - 1, { pluckString: currentSlide - 1 > 0 });
  });

  nextSlideBtn.addEventListener('click', () => {
    if (currentSlide < SLIDE_META.length - 1) goToSlide(currentSlide + 1, { pluckString: true });
  });

  function toggleSound() {
    soundEnabled = !soundEnabled;
    if (!soundEnabled) stopAllAudio();
    soundBtns.forEach((b) => {
      b.classList.toggle('is-active', soundEnabled);
      b.setAttribute('aria-pressed', String(soundEnabled));
    });
  }
  soundBtns.forEach((b) => b.addEventListener('click', toggleSound));

  notesBtns.forEach((b) => b.addEventListener('click', () => setNotesOpen(notesDrawer.hidden)));
  document.getElementById('closeNotesBtn').addEventListener('click', () => setNotesOpen(false));
  notesBackdrop.addEventListener('click', () => setNotesOpen(false));

  function toggleFullscreen() {
    if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }
  fullscreenBtns.forEach((b) => b.addEventListener('click', toggleFullscreen));

  window.addEventListener('keydown', (e) => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.target.isContentEditable) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === 'ArrowRight' || e.key === 'PageDown') {
      e.preventDefault();
      if (currentSlide < SLIDE_META.length - 1) goToSlide(currentSlide + 1, { pluckString: true });
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault();
      if (currentSlide > 0) goToSlide(currentSlide - 1, { pluckString: currentSlide - 1 > 0 });
    } else if (e.key >= '0' && e.key <= '6') {
      e.preventDefault();
      const target = Number(e.key);
      goToSlide(target, { pluckString: target > 0 });
    } else if (e.key === 'n' || e.key === 'N') {
      e.preventDefault();
      setNotesOpen(notesDrawer.hidden);
    } else if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      toggleSound();
    } else if (e.key === 'f' || e.key === 'F') {
      e.preventDefault();
      toggleFullscreen();
    } else if (e.key === 'Escape' && !notesDrawer.hidden) {
      e.preventDefault();
      setNotesOpen(false);
    }
  });

  window.addEventListener('resize', () => {
    if (currentSlide === 3) refreshHandBox();
  });
}

function resolveInitialSlide() {
  const found = SLIDE_META.find((m) => m.hash === window.location.hash);
  return found ? found.id : 0;
}

initRedundancyDemo();
initPipelineDemo();
initBiomechDemo();
initAcousticDemo();
initBenchmarksDemo();
initLiveStage();
initNavigation();
goToSlide(resolveInitialSlide(), { pluckString: false });
