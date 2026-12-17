/**
 * Browser controller connecting MicInput, PracticeEngine, HighwayView, ScoreStore,
 * and the main visualizer bridge (`window.FretboardApp`).
 */

import { HighwayView } from './highway-view.js';
import { MicInput } from './mic-input.js';
import { computeRecentRms, detectMonophonicPitch, midiToName } from './pitch-detector.js';
import { PracticeEngine, ScoreStore } from './practice-engine.js';

function rmsToMeterPct(rms) {
  const db = 20 * Math.log10(Math.max(rms, 1e-5));
  return Math.max(0, Math.min(100, ((db + 66) / 60) * 100));
}

function initPracticeController() {
  const app = window.FretboardApp;
  if (!app) return;

  const panelEl = document.getElementById('practicePanel');
  const workspaceEl = document.getElementById('workspace');
  const peekTabBtn = document.getElementById('practicePeekTabBtn');
  const toggleBtn = document.getElementById('practiceToggleBtn');
  const starsBadgeEl = document.getElementById('practiceStarsBadge');
  const canvasEl = document.getElementById('practiceHighway');
  if (!panelEl || !toggleBtn || !canvasEl) return;

  const micBtn = document.getElementById('practiceMicBtn');
  const micBtnLabel = document.getElementById('practiceMicLabel');
  const micLevelFill = document.getElementById('practiceMicLevelFill');
  const gateMarkerEl = document.getElementById('practiceGateMarker');
  const liveNoteEl = document.getElementById('practiceLiveNote');
  const micSelectEl = document.getElementById('practiceMicSelect');
  const modeGroup = document.getElementById('practiceModeGroup');
  const chordModeGroup = document.getElementById('practiceChordModeGroup');
  const loopBtn = document.getElementById('practiceLoopBtn');
  const loopPillEl = document.getElementById('practiceLoopPill');
  const previewBtn = document.getElementById('practicePreviewBtn');
  const skipBtn = document.getElementById('practiceSkipBtn');
  const pauseBtn = document.getElementById('practicePauseBtn');
  const restartBtn = document.getElementById('practiceRestartBtn');
  const optionsMenu = document.getElementById('practiceOptionsMenu');

  const gateSlider = document.getElementById('practiceGateSlider');
  const gateValueEl = document.getElementById('practiceGateValue');
  const calibrateBtn = document.getElementById('practiceCalibrateBtn');
  const octaveToggle = document.getElementById('practiceOctaveToggle');
  const latencySlider = document.getElementById('practiceLatencySlider');
  const latencyValueEl = document.getElementById('practiceLatencyValue');

  const targetEl = document.getElementById('practiceTarget');
  const coachEl = document.getElementById('practiceCoach');
  const streakEl = document.getElementById('practiceStreak');
  const accuracyEl = document.getElementById('practiceAccuracy');

  const summaryEl = document.getElementById('practiceSummary');
  const summaryStarsEl = document.getElementById('practiceSummaryStars');
  const summaryTitleEl = document.getElementById('practiceSummaryTitle');
  const summaryAccEl = document.getElementById('practiceSummaryAcc');
  const summaryStreakEl = document.getElementById('practiceSummaryStreak');
  const summaryRecordEl = document.getElementById('practiceSummaryRecord');
  const retryBtn = document.getElementById('practiceRetryBtn');
  const switchRhythmBtn = document.getElementById('practiceSwitchRhythmBtn');
  const closeSummaryBtn = document.getElementById('practiceCloseSummaryBtn');

  const scoreStore = new ScoreStore();
  const micInput = new MicInput();
  const engine = new PracticeEngine();
  const highway = new HighwayView(canvasEl);

  let isPracticeOpen = false;
  let rafId = null;
  let pendingLoopStartIdx = null;
  let lastSyncedStepIdx = -1;
  let micStartedAtMs = null;
  let maxSeenRmsSinceStart = 0;
  let calibState = null;

  function cancelCalibration() {
    if (!calibState) return;
    calibState = null;
    if (calibrateBtn) {
      calibrateBtn.disabled = false;
      calibrateBtn.textContent = 'Calibrate';
    }
  }

  function updateGateMarker() {
    if (gateMarkerEl) {
      gateMarkerEl.style.left = `${rmsToMeterPct(engine.rmsGate).toFixed(1)}%`;
    }
  }

  async function refreshMicDevices(preferredId = null) {
    if (!micSelectEl) return;
    const devices = await micInput.listDevices();
    const activeId = preferredId ?? micInput.getActiveDeviceInfo().deviceId ?? micSelectEl.value;
    micSelectEl.innerHTML = '<option value="">Default mic</option>';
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

  function currentSongMeta() {
    const state = app.getState();
    return {
      title: state.title || '',
      difficulty: state.difficulty || 'hard',
      tuningKey: state.tuningKey || 'standard',
      capo: state.capo || 0,
      numSteps: state.sequence?.length || 0,
    };
  }

  function refreshStarsBadge() {
    const best = scoreStore.getBest(currentSongMeta());
    if (!best || !best.stars) {
      starsBadgeEl.hidden = true;
      starsBadgeEl.textContent = '';
      return;
    }
    starsBadgeEl.hidden = false;
    starsBadgeEl.textContent = `${'★'.repeat(best.stars)}${'☆'.repeat(3 - best.stars)} ${Math.round(best.accuracy * 100)}%`;
    starsBadgeEl.title = `Best score: ${best.stars}/3 stars (${Math.round(best.accuracy * 100)}%, streak ${best.maxStreak})`;
  }

  function syncSequenceFromApp(resetToCurrent = true) {
    const state = app.getState();
    engine.setConfig({ speed: state.speed || 1.0 });
    engine.setSequence(state.sequence || [], resetToCurrent ? (state.currentStepIdx || 0) : 0);
    const appLoop = app.getLoopRange?.();
    if (appLoop && engine.steps.length) {
      engine.setLoopRange(appLoop.startIdx, appLoop.endIdx);
    }
    pendingLoopStartIdx = null;
    updateLoopUi();
    lastSyncedStepIdx = engine.currentStepIdx;
    highway.snapToStep(engine.currentStepIdx);
    refreshStarsBadge();
    hideSummary();
  }

  function updateLoopUi() {
    if (engine.loopRange) {
      const a = engine.loopRange.startIdx + 1;
      const b = engine.loopRange.endIdx + 1;
      loopBtn.textContent = `Loop ${a}–${b}`;
      loopBtn.classList.add('is-active');
      loopBtn.classList.remove('is-setting');
      loopPillEl.hidden = false;
      loopPillEl.textContent = `Loop A–B: ${a}–${b}`;
    } else if (pendingLoopStartIdx !== null) {
      loopBtn.textContent = `End B? (A=${pendingLoopStartIdx + 1})`;
      loopBtn.classList.remove('is-active');
      loopBtn.classList.add('is-setting');
      loopPillEl.hidden = false;
      loopPillEl.textContent = `A=${pendingLoopStartIdx + 1} · click End B`;
    } else {
      loopBtn.textContent = 'Loop A–B';
      loopBtn.classList.remove('is-active', 'is-setting');
      loopPillEl.hidden = true;
      loopPillEl.textContent = '';
    }
  }

  function updatePauseButton() {
    pauseBtn.hidden = engine.mode !== 'rhythm';
    pauseBtn.textContent = engine.isPaused ? 'Resume' : 'Pause';
  }

  function updateMicButton(suppressed = false) {
    const active = micInput.isActive();
    micBtn.classList.toggle('is-listening', active);
    micBtn.classList.toggle('is-suppressed', active && suppressed);
    if (liveNoteEl) liveNoteEl.hidden = !active;
    if (!active) {
      micBtnLabel.textContent = 'Enable mic';
      micLevelFill.style.width = '0%';
      micLevelFill.classList.remove('above-gate');
      if (liveNoteEl) {
        liveNoteEl.textContent = '–';
        liveNoteEl.classList.remove('is-detected');
      }
    } else if (suppressed) {
      micBtnLabel.textContent = 'Previewing…';
    } else {
      micBtnLabel.textContent = 'Mic active';
    }
  }

  function updateLiveNoteBadge(pitchObj) {
    if (!liveNoteEl || !micInput.isActive()) return;
    if (pitchObj) {
      liveNoteEl.textContent = midiToName(pitchObj.midi);
      liveNoteEl.classList.add('is-detected');
    } else {
      liveNoteEl.textContent = '–';
      liveNoteEl.classList.remove('is-detected');
    }
  }

  function updateTelemetry(nowMs = performance.now()) {
    const step = engine.getCurrentStep();
    if (!step) {
      targetEl.textContent = '–';
    } else {
      const targetNames = engine.getTargetMidis(step).map((m) => midiToName(m)).join(' + ');
      targetEl.textContent = step.label && step.label !== targetNames
        ? `${step.label} (${targetNames})`
        : targetNames;
    }

    const deadMic = micInput.isActive()
      && micStartedAtMs !== null
      && (nowMs - micStartedAtMs) > 3000
      && maxSeenRmsSinceStart < 0.00015;

    if (deadMic) {
      coachEl.dataset.status = 'wrong';
      coachEl.textContent = 'No audio received from mic — pick another input in Options or check your system mic.';
    } else {
      const coaching = engine.lastCoaching || { status: 'idle', text: 'Play the displayed note or chord…' };
      coachEl.dataset.status = coaching.status;
      coachEl.textContent = coaching.text;
    }

    const summary = engine.getSummary();
    streakEl.textContent = `×${summary.streak}`;
    accuracyEl.textContent = summary.attempted > 0 ? `${summary.accuracyPct}%` : '–';
  }

  function showSummary() {
    const summary = engine.getSummary();
    const { isNewBest } = scoreStore.saveAttempt(currentSongMeta(), summary);
    refreshStarsBadge();

    summaryStarsEl.textContent = `${'★'.repeat(summary.stars)}${'☆'.repeat(3 - summary.stars)}`;
    summaryTitleEl.textContent = summary.stars === 3
      ? 'Great job, song mastered!'
      : summary.stars >= 1
        ? 'Sequence complete!'
        : 'Keep practicing!';
    summaryAccEl.textContent = `${summary.accuracyPct}% (${summary.hits}/${summary.attempted})`;
    summaryStreakEl.textContent = `×${summary.maxStreak}`;
    summaryRecordEl.hidden = !isNewBest;
    switchRhythmBtn.hidden = engine.mode === 'rhythm';
    summaryEl.hidden = false;
  }

  function hideSummary() {
    summaryEl.hidden = true;
  }

  function handleEngineEvent(evt, nowMs = performance.now()) {
    if (!evt) return;
    if (evt.event === 'hit') {
      app.flashHitPositions(evt.completedStep?.positions || []);
      const label = evt.judgment === 'perfect'
        ? 'Perfect!'
        : evt.judgment === 'good'
          ? 'Good'
          : '✓';
      highway.triggerFeedback(
        { kind: evt.judgment || 'hit', label, positions: evt.completedStep?.positions || [] },
        nowMs,
      );
    } else if (evt.event === 'miss') {
      highway.triggerFeedback(
        { kind: 'miss', label: 'Miss', positions: evt.completedStep?.positions || [] },
        nowMs,
      );
    } else if (evt.event === 'skip') {
      highway.triggerFeedback(
        { kind: 'skip', label: 'Skipped', positions: evt.completedStep?.positions || [] },
        nowMs,
      );
    }

    if (evt.finished) {
      app.setMatchedPositions(new Set(), null);
      showSummary();
      return;
    }

    if (engine.currentStepIdx !== lastSyncedStepIdx) {
      lastSyncedStepIdx = engine.currentStepIdx;
      app.goToStep(engine.currentStepIdx, false);
      if (evt.wrappedLoop) {
        highway.snapToStep(engine.currentStepIdx);
      }
    }
  }

  function frameLoop(nowMs) {
    if (!isPracticeOpen) return;

    if (engine.mode === 'rhythm' && engine.lastTickMs !== null && nowMs - engine.lastTickMs > 350) {
      engine.lastTickMs = nowMs - 16;
    }

    const tickEvents = engine.tick(nowMs);
    for (const evt of tickEvents) {
      handleEngineEvent(evt, nowMs);
    }

    if (micInput.isActive()) {
      const frame = micInput.readFrame();
      if (frame) {
        const rms = Math.max(
          computeRecentRms(frame.samples, 1024),
          computeRecentRms(frame.samples, 2048),
        );
        if (rms > maxSeenRmsSinceStart) maxSeenRmsSinceStart = rms;
        micLevelFill.style.width = `${rmsToMeterPct(rms).toFixed(1)}%`;
        micLevelFill.classList.toggle('above-gate', rms >= engine.rmsGate);
        updateMicButton(frame.suppressed);

        if (calibState && !frame.suppressed) {
          calibState.samples.push(rms);
          if (nowMs >= calibState.endMs) {
            const sorted = calibState.samples.slice().sort((a, b) => a - b);
            const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] || 0.001;
            const nextGate = Math.max(
              0.0035,
              Math.min(0.035, Math.round((p95 * 3.0) / 0.0005) * 0.0005),
            );
            engine.setConfig({ rmsGate: nextGate });
            if (gateSlider) gateSlider.value = String(nextGate);
            if (gateValueEl) gateValueEl.textContent = nextGate.toFixed(4);
            updateGateMarker();
            cancelCalibration();
            app.showToast(`Room calibrated: threshold set to ${nextGate.toFixed(4)}`);
          }
        } else if (!frame.suppressed && engine.isRunning && !engine.isPaused && !engine.isFinished) {
          const evt = engine.processAudioFrame(frame.samples, frame.sampleRate, nowMs);
          handleEngineEvent(evt, nowMs);
          updateLiveNoteBadge(engine.lastDetectedPitch);
        } else if (!frame.suppressed && rms >= engine.rmsGate) {
          updateLiveNoteBadge(
            detectMonophonicPitch(frame.samples, frame.sampleRate, { rmsGate: engine.rmsGate })
          );
        } else {
          updateLiveNoteBadge(null);
        }
      }
    }

    app.setMatchedPositions(engine.getActiveMatchedMidis(), engine.getCurrentStep());
    updateTelemetry(nowMs);

    const state = app.getState();
    highway.render(
      {
        steps: engine.steps,
        currentStepIdx: engine.currentStepIdx,
        mode: engine.mode,
        speed: engine.speed,
        songTimeSec: engine.songTimeSec,
        countInRemainingSec: engine.countInRemainingSec,
        isRunning: engine.isRunning,
        isPaused: engine.isPaused,
        isFinished: engine.isFinished,
        matchedMidis: engine.getActiveMatchedMidis(),
        stepResults: engine.stepResults,
        loopRange: engine.loopRange,
        tuning: state.tuning,
      },
      nowMs,
    );

    rafId = requestAnimationFrame(frameLoop);
  }

  function openPracticeMode() {
    if (isPracticeOpen) return;
    app.stopPlayback();
    isPracticeOpen = true;
    panelEl.hidden = false;
    workspaceEl?.classList.add('is-practicing');
    toggleBtn.classList.add('is-active');

    syncSequenceFromApp(true);
    updatePauseButton();
    updateMicButton(false);
    updateGateMarker();
    refreshMicDevices();

    const nowMs = performance.now();
    engine.start(nowMs);
    app.goToStep(engine.currentStepIdx, false);
    highway.resize();
    highway.snapToStep(engine.currentStepIdx);
    updateTelemetry(nowMs);

    rafId = requestAnimationFrame(frameLoop);
  }

  function closePracticeMode() {
    if (!isPracticeOpen) return;
    isPracticeOpen = false;
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    cancelCalibration();
    micInput.stop();
    micStartedAtMs = null;
    maxSeenRmsSinceStart = 0;
    updateMicButton(false);
    engine.pause();
    app.setMatchedPositions(new Set(), null);
    panelEl.hidden = true;
    workspaceEl?.classList.remove('is-practicing', 'show-practice-tab');
    peekTabBtn?.classList.remove('is-active');
    peekTabBtn?.setAttribute('aria-pressed', 'false');
    toggleBtn.classList.remove('is-active');
    if (optionsMenu) optionsMenu.open = false;
  }

  toggleBtn.addEventListener('click', () => {
    if (isPracticeOpen) closePracticeMode();
    else openPracticeMode();
  });

  if (peekTabBtn && workspaceEl) {
    peekTabBtn.addEventListener('click', () => {
      const next = !workspaceEl.classList.contains('show-practice-tab');
      workspaceEl.classList.toggle('show-practice-tab', next);
      peekTabBtn.classList.toggle('is-active', next);
      peekTabBtn.setAttribute('aria-pressed', String(next));
      highway.resize();
    });
  }

  micBtn.addEventListener('click', async () => {
    if (micInput.isActive()) {
      cancelCalibration();
    micInput.stop();
      micStartedAtMs = null;
      maxSeenRmsSinceStart = 0;
      updateMicButton(false);
      return;
    }
    micBtn.disabled = true;
    try {
      const selectedId = micSelectEl?.value || null;
      await micInput.start(selectedId);
      micStartedAtMs = performance.now();
      maxSeenRmsSinceStart = 0;
      await refreshMicDevices();
      updateMicButton(false);
      const devInfo = micInput.getActiveDeviceInfo();
      const labelTxt = devInfo.label ? ` (${devInfo.label})` : '';
      app.showToast(`Mic enabled${labelTxt}: play the displayed note or chord.`);
    } catch (err) {
      micStartedAtMs = null;
      updateMicButton(false);
      app.showToast(err.message);
    } finally {
      micBtn.disabled = false;
    }
  });

  if (micSelectEl) {
    micSelectEl.addEventListener('change', async () => {
      if (!micInput.isActive()) return;
      try {
        await micInput.start(micSelectEl.value || null);
        micStartedAtMs = performance.now();
        maxSeenRmsSinceStart = 0;
        await refreshMicDevices();
        updateMicButton(false);
        app.showToast('Mic input changed.');
      } catch (err) {
        updateMicButton(false);
        app.showToast(err.message);
      }
    });
  }

  navigator?.mediaDevices?.addEventListener?.('devicechange', () => {
    if (isPracticeOpen) refreshMicDevices();
  });

  modeGroup.querySelectorAll('.practice-seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextMode = btn.dataset.practiceMode;
      if (!nextMode || nextMode === engine.mode) return;
      modeGroup.querySelectorAll('.practice-seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setConfig({ mode: nextMode });
      hideSummary();
      const nowMs = performance.now();
      engine.goToStep(engine.currentStepIdx, nowMs);
      engine.start(nowMs);
      updatePauseButton();
      highway.snapToStep(engine.currentStepIdx);
      app.showToast(
        nextMode === 'rhythm'
          ? 'Rhythm Mode: follow the beat after the count-in.'
          : 'Wait Mode: the track waits for the right note.'
      );
    });
  });

  chordModeGroup.querySelectorAll('.practice-seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextChordMode = btn.dataset.chordMode;
      if (!nextChordMode || nextChordMode === engine.chordMode) return;
      chordModeGroup.querySelectorAll('.practice-seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setConfig({ chordMode: nextChordMode });
      app.setMatchedPositions(new Set(), engine.getCurrentStep());
      app.showToast(
        nextChordMode === 'arpeggio'
          ? 'Arpeggio Mode: match chord notes string by string.'
          : 'Chord Mode: strum all notes together.'
      );
    });
  });

  loopBtn.addEventListener('click', () => {
    if (!engine.steps.length) return;
    if (engine.loopRange) {
      engine.clearLoop();
      pendingLoopStartIdx = null;
      updateLoopUi();
      app.setLoopRange?.(null, false);
      app.showToast('Loop A–B disabled.');
      return;
    }
    if (pendingLoopStartIdx === null) {
      pendingLoopStartIdx = engine.currentStepIdx;
      updateLoopUi();
      app.showToast(`Point A set (step ${pendingLoopStartIdx + 1}). Select step B and click again.`);
      return;
    }
    const range = engine.setLoopRange(pendingLoopStartIdx, engine.currentStepIdx);
    pendingLoopStartIdx = null;
    updateLoopUi();
    if (range) {
      app.setLoopRange?.(range, false);
      lastSyncedStepIdx = engine.currentStepIdx;
      app.goToStep(engine.currentStepIdx, false);
      highway.snapToStep(engine.currentStepIdx);
      app.showToast(`Loop A–B active on steps ${range.startIdx + 1} to ${range.endIdx + 1}.`);
    }
  });

  previewBtn.addEventListener('click', () => {
    if (!engine.steps.length) return;
    const durMs = app.previewCurrentStep();
    micInput.suppressFor(durMs + 250);
  });

  skipBtn.addEventListener('click', () => {
    const nowMs = performance.now();
    const evt = engine.skipStep(nowMs);
    handleEngineEvent(evt, nowMs);
  });

  pauseBtn.addEventListener('click', () => {
    if (engine.isPaused) {
      engine.resume(performance.now());
    } else {
      engine.pause();
    }
    updatePauseButton();
  });

  restartBtn.addEventListener('click', () => {
    hideSummary();
    const nowMs = performance.now();
    engine.restart(nowMs);
    lastSyncedStepIdx = engine.currentStepIdx;
    app.goToStep(engine.currentStepIdx, false);
    highway.snapToStep(engine.currentStepIdx);
    updatePauseButton();
    if (optionsMenu) optionsMenu.open = false;
  });

  gateSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    engine.setConfig({ rmsGate: val });
    gateValueEl.textContent = val.toFixed(4);
    updateGateMarker();
  });

  if (calibrateBtn) {
    calibrateBtn.addEventListener('click', async () => {
      if (calibState) return;
      calibrateBtn.disabled = true;
      calibrateBtn.textContent = 'Listening…';
      try {
        if (!micInput.isActive()) {
          await micInput.start(micSelectEl?.value || null);
          micStartedAtMs = performance.now();
          maxSeenRmsSinceStart = 0;
          await refreshMicDevices();
          updateMicButton(false);
        }
        calibState = { endMs: performance.now() + 1200, samples: [] };
        app.showToast('Stay silent for 1.2 s to calibrate room noise…');
      } catch (err) {
        calibrateBtn.disabled = false;
        calibrateBtn.textContent = 'Calibrate';
        app.showToast(err.message);
      }
    });
  }

  octaveToggle.addEventListener('change', (e) => {
    engine.setConfig({ octaveLenient: e.target.checked });
  });

  latencySlider.addEventListener('input', (e) => {
    const val = parseInt(e.target.value, 10) || 0;
    engine.setConfig({ latencyOffsetMs: val });
    latencyValueEl.textContent = `${val >= 0 ? '+' : ''}${val} ms`;
  });

  retryBtn.addEventListener('click', () => {
    hideSummary();
    const nowMs = performance.now();
    engine.restart(nowMs);
    lastSyncedStepIdx = engine.currentStepIdx;
    app.goToStep(engine.currentStepIdx, false);
    highway.snapToStep(engine.currentStepIdx);
    updatePauseButton();
  });

  switchRhythmBtn.addEventListener('click', () => {
    const rhythmBtn = modeGroup.querySelector('[data-practice-mode="rhythm"]');
    if (rhythmBtn) {
      modeGroup.querySelectorAll('.practice-seg-btn').forEach((b) => b.classList.remove('active'));
      rhythmBtn.classList.add('active');
    }
    engine.setConfig({ mode: 'rhythm' });
    hideSummary();
    const nowMs = performance.now();
    engine.restart(nowMs);
    lastSyncedStepIdx = engine.currentStepIdx;
    app.goToStep(engine.currentStepIdx, false);
    highway.snapToStep(engine.currentStepIdx);
    updatePauseButton();
  });

  closeSummaryBtn.addEventListener('click', () => {
    hideSummary();
  });

  window.addEventListener('keydown', (e) => {
    if (!isPracticeOpen || app.isPresentationOpen?.() || app.isRecorderOpen?.() || app.isYoutubeModalOpen?.()) return;
    const tag = e.target.tagName;
    const isTextEntry = (tag === 'INPUT' && !['range', 'checkbox', 'button'].includes(e.target.type))
      || tag === 'TEXTAREA'
      || tag === 'SELECT';
    if (isTextEntry || e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.code === 'Space') {
      e.preventDefault();
      if (engine.mode === 'rhythm') {
        pauseBtn.click();
      } else {
        previewBtn.click();
      }
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      previewBtn.click();
    } else if (e.key === 's' || e.key === 'S') {
      e.preventDefault();
      skipBtn.click();
    } else if (e.key === 'Escape') {
      const drawer = document.getElementById('inspectorDrawer');
      if (drawer && !drawer.hidden) return;
      if (optionsMenu?.open) {
        optionsMenu.open = false;
      } else if (!summaryEl.hidden) {
        hideSummary();
      } else {
        closePracticeMode();
      }
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && isPracticeOpen && engine.mode === 'rhythm' && !engine.isPaused) {
      engine.pause();
      updatePauseButton();
    }
  });

  app.subscribe((eventName, payload) => {
    if (eventName === 'recorderOpened') {
      if (micInput.isActive()) {
        cancelCalibration();
    micInput.stop();
        micStartedAtMs = null;
        maxSeenRmsSinceStart = 0;
        updateMicButton(false);
      }
      if (isPracticeOpen && engine.mode === 'rhythm' && !engine.isPaused) {
        engine.pause();
        updatePauseButton();
      }
      return;
    }
    if (eventName === 'sequenceLoaded') {
      syncSequenceFromApp(false);
      if (isPracticeOpen) {
        engine.start(performance.now());
        app.goToStep(engine.currentStepIdx, false);
        updatePauseButton();
        updateTelemetry();
      }
      return;
    }
    if (eventName === 'loopChanged') {
      if (payload?.loopRange) {
        engine.setLoopRange(payload.loopRange.startIdx, payload.loopRange.endIdx);
      } else {
        engine.clearLoop();
      }
      pendingLoopStartIdx = null;
      updateLoopUi();
      if (isPracticeOpen) {
        lastSyncedStepIdx = engine.currentStepIdx;
        app.goToStep(engine.currentStepIdx, false);
        highway.snapToStep(engine.currentStepIdx);
        updateTelemetry();
      }
      return;
    }
    if (eventName === 'rewind') {
      if (!isPracticeOpen) return;
      const nowMs = performance.now();
      hideSummary();
      if (engine.isFinished) {
        engine.restart(nowMs);
      } else {
        engine.goToStep(payload?.stepIdx ?? 0, nowMs);
      }
      lastSyncedStepIdx = engine.currentStepIdx;
      highway.snapToStep(engine.currentStepIdx);
      updatePauseButton();
      updateTelemetry(nowMs);
      return;
    }
    if (eventName === 'stepSelected') {
      if (!isPracticeOpen) return;
      const nowMs = performance.now();
      hideSummary();
      engine.goToStep(payload.stepIdx, nowMs);
      lastSyncedStepIdx = engine.currentStepIdx;
      highway.snapToStep(engine.currentStepIdx);
      updateTelemetry();
      return;
    }
    if (eventName === 'speedChanged') {
      engine.setConfig({ speed: payload.speed || 1.0 });
      return;
    }
    if (eventName === 'fretClick') {
      if (!isPracticeOpen) return;
      micInput.suppressFor(950);
      const nowMs = performance.now();
      const evt = engine.processVirtualNote(payload, nowMs);
      handleEngineEvent(evt, nowMs);
      app.setMatchedPositions(engine.getActiveMatchedMidis(), engine.getCurrentStep());
      updateTelemetry();
    }
  });

  updateGateMarker();
  refreshStarsBadge();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initPracticeController);
} else {
  initPracticeController();
}
