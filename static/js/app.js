(function () {
  'use strict';

  const MAX_MB = 10;
  const $ = (id) => document.getElementById(id);

  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const preview = $('preview');
  const lensEmpty = $('lensEmpty');
  const scanline = $('scanline');
  const fileName = $('fileName');
  const browseBtn = $('browseBtn');
  const analyzeBtn = $('analyzeBtn');
  const resultEmpty = $('resultEmpty');
  const resultBusy = $('resultBusy');
  const resultError = $('resultError');
  const resultBody = $('resultBody');
  const sampleButtons = Array.from(document.querySelectorAll('.sample'));

  // What is currently selected: an uploaded File, or the name of a bundled sample.
  const state = { file: null, sample: null, objectUrl: null, busy: false };

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function csrfToken() {
    return document.querySelector('meta[name="csrf-token"]').content;
  }

  /* ---------- showing the selected image ---------- */

  function showPreview(src, label) {
    preview.src = src;
    preview.hidden = false;
    lensEmpty.hidden = true;
    dropzone.classList.add('has-image');
    fileName.textContent = label;
    analyzeBtn.disabled = false;
  }

  function clearResult() {
    resultBody.hidden = true;
    resultBody.innerHTML = '';
    resultError.hidden = true;
    resultBusy.hidden = true;
    resultEmpty.hidden = false;
  }

  function selectFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      return showError('That file is not an image. Choose a JPG or PNG retina photo.');
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      return showError('That file is larger than ' + MAX_MB + ' MB. Choose a smaller image.');
    }
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = URL.createObjectURL(file);
    state.file = file;
    state.sample = null;
    sampleButtons.forEach((b) => b.classList.remove('selected'));
    clearResult();
    showPreview(state.objectUrl, file.name);
  }

  function selectSample(button) {
    state.sample = button.dataset.name;
    state.file = null;
    fileInput.value = '';
    sampleButtons.forEach((b) => b.classList.toggle('selected', b === button));
    clearResult();
    showPreview(button.dataset.url, 'Sample: ' + button.dataset.name);
  }

  /* ---------- choosing images ---------- */

  function openBrowser() { if (!state.busy) fileInput.click(); }

  browseBtn.addEventListener('click', openBrowser);
  dropzone.addEventListener('click', () => { if (!dropzone.classList.contains('has-image')) openBrowser(); });
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openBrowser(); }
  });
  fileInput.addEventListener('change', () => selectFile(fileInput.files[0]));

  ['dragenter', 'dragover'].forEach((type) => dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach((type) => dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
  }));
  dropzone.addEventListener('drop', (e) => selectFile(e.dataTransfer.files[0]));

  sampleButtons.forEach((b) => b.addEventListener('click', () => { if (!state.busy) selectSample(b); }));

  /* ---------- running the model ---------- */

  function setBusy(busy) {
    state.busy = busy;
    analyzeBtn.disabled = busy;
    browseBtn.disabled = busy;
    scanline.hidden = !busy;
    analyzeBtn.textContent = busy ? 'Analyzing…' : 'Analyze image';
    resultBusy.hidden = !busy;
    if (busy) {
      resultEmpty.hidden = true;
      resultBody.hidden = true;
      resultError.hidden = true;
    }
  }

  function showError(message) {
    resultEmpty.hidden = true;
    resultBusy.hidden = true;
    resultBody.hidden = true;
    resultError.textContent = message;
    resultError.hidden = false;
  }

  analyzeBtn.addEventListener('click', async () => {
    if (state.busy || (!state.file && !state.sample)) return;

    const form = new FormData();
    if (state.file) form.append('image', state.file);
    else form.append('sample', state.sample);

    setBusy(true);
    try {
      const response = await fetch(window.PREDICT_URL, {
        method: 'POST',
        headers: { 'X-CSRFToken': csrfToken() },
        body: form,
      });
      let data = {};
      try { data = await response.json(); } catch (_) { /* not JSON */ }
      setBusy(false);
      if (!response.ok) {
        showError(data.error || 'The server returned an error (' + response.status + ').');
        return;
      }
      renderResult(data);
    } catch (err) {
      setBusy(false);
      showError('Could not reach the server. Check that "python manage.py runserver" is still running.');
    }
  });

  /* ---------- drawing the result ---------- */

  function renderResult(r) {
    const notices = [];
    if (!r.looks_like_fundus) {
      notices.push(['warn', 'This image does not look like a retina photo (dark background, reddish disc). ' +
        'The result may be meaningless.']);
    }
    if (r.low_confidence) {
      notices.push(['warn', 'The model is unsure. It is split between <strong>' + escapeHtml(r.label) +
        '</strong> (' + r.confidence + '%) and <strong>' + escapeHtml(r.second_label) +
        '</strong> (' + r.second_confidence + '%). Treat this result with extra caution.']);
    }
    if (r.true_label) {
      notices.push(r.matches_sample_label
        ? ['good', 'This sample\'s true stage is <strong>' + escapeHtml(r.true_label) + '</strong>. The model got it right.']
        : ['bad', 'This sample\'s true stage is <strong>' + escapeHtml(r.true_label) + '</strong>. The model got it wrong.']);
    }

    const rows = r.probabilities.map((p, i) => (
      '<div class="prob-row' + (i === r.label_index ? ' top' : '') + '">' +
        '<span class="name">' + escapeHtml(r.labels[i]) + '</span>' +
        '<span class="bar"><span class="fill" data-width="' + p + '" style="background:var(--s' + i + ')"></span></span>' +
        '<span class="pct">' + p.toFixed(1) + '%</span>' +
      '</div>'
    )).join('');

    const segs = r.labels.map(() => '<span class="scale-seg"></span>').join('');
    const segLabels = r.labels.map((l) => '<span>' + escapeHtml(l) + '</span>').join('');

    resultBody.innerHTML =
      '<h2>Result</h2>' +
      '<div class="verdict">' +
        '<span class="verdict-stage" style="color:var(--s' + r.label_index + ')">' + escapeHtml(r.label) + '</span>' +
        '<span class="verdict-conf"><strong>' + r.confidence + '%</strong> confidence</span>' +
      '</div>' +
      '<p class="verdict-name">' + escapeHtml(r.name) + '</p>' +
      notices.map((n) => '<div class="notice ' + n[0] + '">' + n[1] + '</div>').join('') +
      '<div class="scale" aria-hidden="true">' +
        '<span class="scale-marker" id="scaleMarker"></span>' +
        '<div class="scale-track">' + segs + '</div>' +
        '<div class="scale-labels">' + segLabels + '</div>' +
      '</div>' +
      '<div class="prob-rows" role="group" aria-label="Probability of each stage">' + rows + '</div>' +
      '<div class="info-block"><h3>What this stage means</h3><p>' + escapeHtml(r.summary) + '</p></div>' +
      '<div class="info-block"><h3>Usual next step</h3><p>' + escapeHtml(r.advice) + '</p></div>' +
      '<div class="result-actions">' +
        '<button type="button" class="btn primary" id="printBtn">Print report</button>' +
        '<button type="button" class="btn secondary" id="againBtn">Analyze another image</button>' +
      '</div>' +
      '<p class="print-only">Report created ' + new Date().toLocaleString() +
        '. Educational tool, not a medical diagnosis. See an eye doctor for any health decision.</p>';

    resultEmpty.hidden = true;
    resultError.hidden = true;
    resultBusy.hidden = true;
    resultBody.hidden = false;

    // Animate the bars and the marker from their start position.
    const marker = $('scaleMarker');
    requestAnimationFrame(() => requestAnimationFrame(() => {
      resultBody.querySelectorAll('.fill').forEach((f) => { f.style.width = f.dataset.width + '%'; });
      marker.style.left = (r.label_index * 20 + 10) + '%';
    }));

    if (window.innerWidth <= 820) resultBody.scrollIntoView({ behavior: 'smooth', block: 'start' });

    $('printBtn').addEventListener('click', () => window.print());
    $('againBtn').addEventListener('click', resetAll);
  }

  function resetAll() {
    if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
    state.file = null;
    state.sample = null;
    fileInput.value = '';
    preview.hidden = true;
    preview.removeAttribute('src');
    lensEmpty.hidden = false;
    dropzone.classList.remove('has-image');
    sampleButtons.forEach((b) => b.classList.remove('selected'));
    fileName.textContent = 'No image selected';
    analyzeBtn.disabled = true;
    clearResult();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
})();
