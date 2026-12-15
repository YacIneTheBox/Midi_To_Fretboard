/**
 * Browser controller for live guitar recording -> WAV encoding -> solo transcription
 * -> fretboard/tablature display -> Practice Mode & saved take history.
 */

import {
  GuitarAudioRecorder,
  RecordingStore,
  encodeWav16Mono,
  trimLeadingTrailingSilence,
} from './audio-recorder.js';
import { detectMonophonicPitch, midiToName } from './pitch-detector.js';

function rmsToMeterPct(rms) {
  const db = 20 * Math.log10(Math.max(rms, 1e-5));
  return Math.max(0, Math.min(100, ((db + 60) / 54) * 100));
}

function formatClock(sec) {
  const total = Math.max(0, Math.floor(Number(sec) || 0));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function sanitizeWavFilename(title) {
  const clean = String(title || 'enregistrement')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^A-Za-z0-9._ -]/g, '_')
    .trim()
    .replace(/\s+/g, '_');
  const base = clean || 'enregistrement';
  return base.toLowerCase().endsWith('.wav') ? base : `${base}.wav`;
}

function initRecorderController() {
  const app = window.FretboardApp;
  if (!app) return;

  const openBtn = document.getElementById('openRecorderBtn');
  const overlayEl = document.getElementById('recorderOverlay');
  const closeBtn = document.getElementById('closeRecorderBtn');
  const headDotEl = document.getElementById('recorderHeadDot');
  const statusBadgeEl = document.getElementById('recorderStatusBadge');
  const titleInput = document.getElementById('recorderTitleInput');
  const micSelectEl = document.getElementById('recorderMicSelect');
  const countInToggle = document.getElementById('recorderCountInToggle');
  const bpmInput = document.getElementById('recorderBpmInput');
  const beatDotEl = document.getElementById('recorderBeatDot');

  const timerEl = document.getElementById('recorderTimer');
  const clipBadgeEl = document.getElementById('recorderClipBadge');
  const liveNoteEl = document.getElementById('recorderLiveNote');
  const levelFillEl = document.getElementById('recorderLevelFill');
  const statusTextEl = document.getElementById('recorderStatusText');

  const lastTakeBox = document.getElementById('recorderLastTakeBox');
  const previewAudioEl = document.getElementById('recorderPreviewAudio');
  const downloadLastWavBtn = document.getElementById('recorderDownloadLastWavBtn');

  const retakeBtn = document.getElementById('recorderRetakeBtn');
  const startStopBtn = document.getElementById('recorderStartStopBtn');
  const startStopLabel = document.getElementById('recorderStartStopLabel');

  const savedSectionEl = document.getElementById('savedRecordingsSection');
  const savedListEl = document.getElementById('savedRecordingsList');

  if (!openBtn || !overlayEl || !startStopBtn) return;

  const store = new RecordingStore();
  const recorder = new GuitarAudioRecorder();

  let rafId = null;
  let isSubmitting = false;
  let lastPreviewUrl = null;
  let lastPreviewBlob = null;
  let lastPreviewName = 'enregistrement.wav';
  let nextTakeNumber = store.list().length + 1;

  function renderSavedRecordings() {
    if (!savedSectionEl || !savedListEl) return;
    const items = store.list();
    savedSectionEl.hidden = items.length === 0;
    savedListEl.innerHTML = '';

    for (const entry of items) {
      const row = document.createElement('div');
      row.className = 'saved-rec-row';

      const loadBtn = document.createElement('button');
      loadBtn.type = 'button';
      loadBtn.className = 'menu-item btn';

      const span = document.createElement('span');
      span.textContent = entry.title;

      const meta = document.createElement('small');
      const durTxt = entry.durationSec > 0 ? ` · ${entry.durationSec.toFixed(1)} s` : '';
      meta.textContent = `${entry.numSteps} étapes${durTxt}`;
      span.appendChild(meta);
      loadBtn.appendChild(span);

      loadBtn.addEventListener('click', () => {
        app.loadSavedRecording?.(entry);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'saved-rec-del';
      delBtn.title = 'Supprimer cet enregistrement';
      delBtn.setAttribute('aria-label', `Supprimer ${entry.title}`);
      delBtn.textContent = '×';
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        store.remove(entry.id);
        renderSavedRecordings();
        app.showToast(`Enregistrement « ${entry.title} » supprimé.`);
      });

      row.appendChild(loadBtn);
      row.appendChild(delBtn);
      savedListEl.appendChild(row);
    }
  }

  function setStatus(text, tone = '') {
    statusTextEl.textContent = text;
    statusTextEl.className = tone ? `recorder-status-text ${tone}` : 'recorder-status-text';
  }

  function setPreviewTake(blob, filename) {
    if (lastPreviewUrl) {
      URL.revokeObjectURL(lastPreviewUrl);
      lastPreviewUrl = null;
    }
    lastPreviewBlob = blob;
    lastPreviewName = filename;
    if (!blob) {
      lastTakeBox.hidden = true;
      previewAudioEl.removeAttribute('src');
      return;
    }
    lastPreviewUrl = URL.createObjectURL(blob);
    previewAudioEl.src = lastPreviewUrl;
    lastTakeBox.hidden = false;
  }

  function updatePhaseUi(phase = 'idle', beat = null) {
    statusBadgeEl.dataset.phase = phase;
    headDotEl.classList.toggle('is-live', phase === 'recording');
    startStopBtn.classList.toggle('is-recording', phase === 'recording' || phase === 'countIn');

    if (phase === 'countIn') {
      statusBadgeEl.textContent = `Décompte ${beat ?? ''}`.trim();
      startStopLabel.textContent = 'Annuler (Espace)';
      retakeBtn.hidden = false;
      setStatus(`Préparez vos mains : ${beat}…`, 'is-warn');
      beatDotEl.classList.add('is-flash');
    } else if (phase === 'recording') {
      statusBadgeEl.textContent = 'Enregistrement';
      startStopLabel.textContent = 'Arrêter & Transcrire (Espace)';
      retakeBtn.hidden = false;
      setStatus('Enregistrement en cours… Jouez votre passage, puis arrêtez avec Espace.');
      beatDotEl.classList.remove('is-flash');
    } else if (phase === 'error') {
      statusBadgeEl.textContent = 'Micro requis';
      startStopLabel.textContent = 'Réessayer le micro';
      retakeBtn.hidden = true;
      beatDotEl.classList.remove('is-flash');
    } else {
      statusBadgeEl.textContent = 'Prêt';
      startStopLabel.textContent = 'Démarrer (Espace)';
      retakeBtn.hidden = true;
      timerEl.textContent = '0:00';
      beatDotEl.classList.remove('is-flash');
    }
  }

  async function refreshMicDevices(preferredId = null) {
    if (!micSelectEl) return;
    const devices = await recorder.listDevices();
    const activeId = preferredId ?? recorder.getActiveDeviceInfo().deviceId ?? micSelectEl.value;
    micSelectEl.innerHTML = '<option value="">Micro par défaut</option>';
    for (const dev of devices) {
      if (!dev.deviceId) continue;
      const opt = document.createElement('option');
      opt.value = dev.deviceId;
      opt.textContent = dev.label;
      micSelectEl.appendChild(opt);
    }
    if (activeId && [...micSelectEl.options].some((o) => o.value === activeId)) {
      micSelectEl.value = activeId;
    }
  }

  function monitorFrame(nowMs) {
    if (overlayEl.hidden) {
      rafId = null;
      return;
    }

    if (recorder.isArmed()) {
      const frame = recorder.readMonitorFrame();
      if (frame) {
        const pct = rmsToMeterPct(frame.rms);
        levelFillEl.style.width = `${pct.toFixed(1)}%`;
        levelFillEl.classList.toggle('is-hot', pct >= 70 && frame.peak < 0.96);
        levelFillEl.classList.toggle('is-clip', frame.peak >= 0.96);
        clipBadgeEl.hidden = frame.peak < 0.96;

        if (frame.rms >= 0.004) {
          const pitch = detectMonophonicPitch(frame.samples, frame.sampleRate, { rmsGate: 0.004 });
          if (pitch) {
            liveNoteEl.textContent = midiToName(pitch.midi);
            liveNoteEl.classList.add('is-detected');
          } else {
            liveNoteEl.textContent = '–';
            liveNoteEl.classList.remove('is-detected');
          }
        } else {
          liveNoteEl.textContent = '–';
          liveNoteEl.classList.remove('is-detected');
        }
      }
    } else {
      levelFillEl.style.width = '0%';
      levelFillEl.classList.remove('is-hot', 'is-clip');
      clipBadgeEl.hidden = true;
      liveNoteEl.textContent = '–';
      liveNoteEl.classList.remove('is-detected');
    }

    if (recorder.isRecording()) {
      const elapsedSec = recorder.getElapsedSec(nowMs);
      timerEl.textContent = formatClock(elapsedSec);
      const bpmVal = Number(bpmInput.value);
      if (Number.isFinite(bpmVal) && bpmVal >= 30 && bpmVal <= 240) {
        const beatPhase = (elapsedSec * (bpmVal / 60)) % 1;
        beatDotEl.classList.toggle('is-flash', beatPhase < 0.18);
      } else {
        beatDotEl.classList.remove('is-flash');
      }
    }

    rafId = requestAnimationFrame(monitorFrame);
  }

  async function armMicrophone() {
    try {
      await recorder.arm(micSelectEl.value || null);
      await refreshMicDevices();
      updatePhaseUi('idle');
      setStatus('Jouez quelques notes pour vérifier votre micro, puis lancez l’enregistrement.');
      return true;
    } catch (err) {
      updatePhaseUi('error');
      setStatus(err.message, 'is-error');
      return false;
    }
  }

  async function openModal({ keepStatus = false } = {}) {
    app.notifyRecorderOpened?.();
    if (!titleInput.value.trim() || /^Enregistrement \d+$/.test(titleInput.value.trim())) {
      titleInput.value = `Enregistrement ${nextTakeNumber}`;
    }
    overlayEl.hidden = false;
    if (!keepStatus) {
      updatePhaseUi('idle');
      setStatus('Initialisation du microphone…');
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(monitorFrame);
    }
    const ok = await armMicrophone();
    if (ok && keepStatus) {
      updatePhaseUi('idle');
    }
  }

  function closeModal() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    recorder.disarm();
    overlayEl.hidden = true;
    updatePhaseUi('idle');
  }

  async function processWavAndTranscribe(wavBytes, durationSec, title, bpmOpt) {
    const filename = sanitizeWavFilename(title);
    const wavBlob = new Blob([wavBytes], { type: 'audio/wav' });
    const wavFile = new File([wavBlob], filename, { type: 'audio/wav' });
    setPreviewTake(wavBlob, filename);

    closeModal();
    isSubmitting = true;
    try {
      const parsed = await app.transcribeRecordedFile(wavFile, {
        source: 'solo',
        displayTitle: title,
        bpm: bpmOpt,
        wavBlob,
      });
      if (parsed && Array.isArray(parsed.sequence) && parsed.sequence.length) {
        store.save({ title, durationSec, payload: parsed });
        nextTakeNumber++;
        renderSavedRecordings();
        return parsed;
      }
      await openModal({ keepStatus: true });
      setStatus(
        'Aucune note exploitable détectée — réécoutez votre prise ci-dessous ou rapprochez le micro.',
        'is-error',
      );
      return null;
    } finally {
      isSubmitting = false;
    }
  }

  async function finishRecordingAndTranscribe() {
    if (isSubmitting) return;
    const res = recorder.stopRecording();
    if (res.isSilent || res.durationSec < 0.2) {
      updatePhaseUi('idle');
      setStatus(
        'Aucun signal détecté (prise trop faible ou muette). Vérifiez le micro et réessayez.',
        'is-warn',
      );
      return;
    }

    const title = titleInput.value.trim() || `Enregistrement ${nextTakeNumber}`;
    const bpmVal = Number(bpmInput.value);
    const bpmOpt = Number.isFinite(bpmVal) && bpmVal >= 20 && bpmVal <= 300
      ? String(Math.round(bpmVal))
      : '';

    await processWavAndTranscribe(res.wavBytes, res.durationSec, title, bpmOpt);
  }

  async function startOrStopRecording() {
    if (isSubmitting) return;

    if (recorder.isCountingIn()) {
      recorder.cancelRecording();
      updatePhaseUi('idle');
      setStatus('Décompte annulé. Appuyez sur Démarrer (Espace).');
      return;
    }

    if (recorder.isRecording()) {
      await finishRecordingAndTranscribe();
      return;
    }

    if (!recorder.isArmed()) {
      const ok = await armMicrophone();
      if (!ok) return;
    }

    const bpmVal = Number(bpmInput.value);
    const safeBpm = Number.isFinite(bpmVal) && bpmVal >= 30 && bpmVal <= 240 ? bpmVal : 90;

    await recorder.startRecording({
      countIn: countInToggle.checked,
      bpm: safeBpm,
      maxDurationSec: 300,
      onStateChange: ({ phase, beat }) => {
        updatePhaseUi(phase, beat);
      },
      onAutoStop: () => {
        app.showToast('Durée maximale de 5 minutes atteinte : transcription lancée.');
        finishRecordingAndTranscribe();
      },
    });
  }

  openBtn.addEventListener('click', () => {
    if (!overlayEl.hidden) closeModal();
    else openModal();
  });

  closeBtn.addEventListener('click', () => closeModal());

  overlayEl.addEventListener('click', (e) => {
    if (e.target === overlayEl && !recorder.isRecording() && !recorder.isCountingIn()) {
      closeModal();
    }
  });

  startStopBtn.addEventListener('click', () => {
    startOrStopRecording();
  });

  retakeBtn.addEventListener('click', () => {
    if (isSubmitting) return;
    recorder.cancelRecording();
    updatePhaseUi('idle');
    startOrStopRecording();
  });

  micSelectEl.addEventListener('change', async () => {
    if (overlayEl.hidden || recorder.isRecording() || recorder.isCountingIn()) return;
    await armMicrophone();
  });

  downloadLastWavBtn.addEventListener('click', () => {
    if (!lastPreviewBlob) return;
    const url = URL.createObjectURL(lastPreviewBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = lastPreviewName;
    a.click();
    URL.revokeObjectURL(url);
  });

  window.addEventListener('keydown', (e) => {
    if (overlayEl.hidden) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopImmediatePropagation();
      closeModal();
      return;
    }
    if (e.code === 'Space') {
      const tag = e.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      e.preventDefault();
      e.stopImmediatePropagation();
      startOrStopRecording();
    }
  });

  navigator?.mediaDevices?.addEventListener?.('devicechange', () => {
    if (!overlayEl.hidden) refreshMicDevices();
  });

  app.submitRecordedPcm = async (samples, sampleRate, opts = {}) => {
    const trimmed = trimLeadingTrailingSilence(samples, sampleRate);
    if (trimmed.isSilent) return null;
    const wavBytes = encodeWav16Mono(trimmed.samples, sampleRate);
    const title = opts.title || `Enregistrement ${nextTakeNumber}`;
    return processWavAndTranscribe(wavBytes, trimmed.durationSec, title, opts.bpm || '');
  };

  renderSavedRecordings();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initRecorderController);
} else {
  initRecorderController();
}
