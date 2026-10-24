const form = document.getElementById('prediction-form');
const textarea = document.getElementById('news-input');
const charCounter = document.getElementById('char-counter');
const validationMessage = document.getElementById('validation-message');
const loadingPanel = document.getElementById('loading-panel');
const submitBtn = document.getElementById('submit-btn');
const resultSection = document.getElementById('result-section');
const anotherBtn = document.getElementById('another-btn');
const clearBtn = document.getElementById('clear-btn');
const modeButtons = document.querySelectorAll('[data-input-mode]');
const urlInputPanel = document.getElementById('url-input-panel');
const fileInputPanel = document.getElementById('file-input-panel');
const newsUrl = document.getElementById('news-url');
const extractUrlButton = document.getElementById('extract-url-btn');
const newsFile = document.getElementById('news-file');
const fileStatus = document.getElementById('file-status');
const fieldGroup = textarea?.closest('.field-group');
const summarizeButton = document.getElementById('summarize-btn');
const downloadReportButton = document.getElementById('download-report-btn');
let articleSource = {};
let lastPrediction = null;
let loadingArticleFromUrl = false;
let inputMode = 'text';

const resultCard = document.getElementById('result-card');
const resultPrediction = document.getElementById('result-prediction');
const resultConfidence = document.getElementById('result-confidence');
const resultFake = document.getElementById('result-fake');
const resultReal = document.getElementById('result-real');
const progressFake = document.getElementById('progress-fake');
const progressReal = document.getElementById('progress-real');
const progressFakeText = document.getElementById('progress-fake-text');
const progressRealText = document.getElementById('progress-real-text');

if (textarea) {
  const updateCounter = () => {
    const count = textarea.value.length;
    charCounter.textContent = `${count} / 20000`;
  };

  textarea.addEventListener('input', updateCounter);
  textarea.addEventListener('input', () => {
    if (loadingArticleFromUrl) return;
    articleSource = {};
    lastPrediction = null;
    resultSection?.classList.add('hidden');
  });
  updateCounter();
}

function setInputMode(mode) {
  inputMode = mode;
  modeButtons.forEach((button) => {
    const selected = button.dataset.inputMode === mode;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  });
  urlInputPanel?.classList.toggle('hidden', mode !== 'url');
  fileInputPanel?.classList.toggle('hidden', mode !== 'file');
  fieldGroup?.classList.toggle('hidden', mode !== 'text');
  setValidation('');
}

modeButtons.forEach((button) => {
  button.addEventListener('click', () => setInputMode(button.dataset.inputMode));
});

async function loadArticleFromUrl() {
  const url = newsUrl?.value.trim();
  if (!url) {
    setValidation('Enter an article URL first.');
    newsUrl?.focus();
    return;
  }

  extractUrlButton.disabled = true;
  extractUrlButton.textContent = 'Loading...';
  setValidation('Loading article text...');

  try {
    const response = await fetch('/api/extract-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) throw new Error(result.error || 'Could not load this article.');
    textarea.value = result.news;
    articleSource = { ...(result.source || {}), canonical_url: result.url || result.source?.canonical_url || url };
    loadingArticleFromUrl = true;
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    loadingArticleFromUrl = false;
    setInputMode('text');
    setValidation('Article text loaded. Review it, then run detection.');
  } catch (error) {
    setValidation(error.message || 'Could not load this article.');
  } finally {
    extractUrlButton.disabled = false;
    extractUrlButton.textContent = 'Load Article';
  }
}

extractUrlButton?.addEventListener('click', loadArticleFromUrl);

newsFile?.addEventListener('change', () => {
  const file = newsFile.files?.[0];
  if (!file) return;
  const supportedFile = /\.(txt|md|html?)$/i.test(file.name)
    || ['text/plain', 'text/markdown', 'text/html'].includes(file.type);
  if (!supportedFile) {
    newsFile.value = '';
    setValidation('Choose a plain text, Markdown, or HTML file.');
    return;
  }
  if (file.size > 1024 * 1024) {
    newsFile.value = '';
    fileStatus.textContent = 'That file is larger than 1 MB.';
    setValidation('Choose a file smaller than 1 MB.');
    return;
  }

  const reader = new FileReader();
  reader.addEventListener('load', () => {
    textarea.value = String(reader.result || '');
    articleSource = {};
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    fileStatus.textContent = `${file.name} loaded. Review it before detection.`;
    setInputMode('text');
    setValidation('File text loaded. Review it, then run detection.');
  });
  reader.addEventListener('error', () => {
    fileStatus.textContent = 'The selected file could not be read.';
    setValidation('Could not read that file. Try a plain text, Markdown, or HTML file.');
  });
  reader.readAsText(file);
});

function setValidation(message = '') {
  if (!validationMessage) return;
  validationMessage.textContent = message;
}

function validateInput(text) {
  if (!text.trim()) {
    return 'Please enter a news article.';
  }
  if (text.trim().length < 50) {
    return 'Please enter a longer news article for better analysis.';
  }
  if (text.length > 20000) {
    return 'News article is too long. Please shorten the text.';
  }
  const minimumWords = Number(textarea.dataset.minWords || 50);
  if (text.trim().split(/\s+/).filter(Boolean).length < minimumWords) {
    return `Please paste the full article (at least ${minimumWords} words). Short headlines do not provide enough context for reliable classification.`;
  }
  return '';
}

function renderPrediction(data) {
  if (!resultSection || !resultCard || !resultPrediction || !resultConfidence || !resultFake || !resultReal) return;

  const isReal = data.prediction === 'REAL';
  resultCard.classList.toggle('real', isReal);
  resultCard.classList.toggle('fake', !isReal);

  resultPrediction.textContent = isReal ? 'LIKELY REAL' : 'LIKELY FAKE';
  lastPrediction = data;
  resultConfidence.textContent = `${data.confidence}%`;
  resultFake.textContent = `${Math.round(data.fake_probability * 100)}%`;
  resultReal.textContent = `${Math.round(data.real_probability * 100)}%`;

  const fakePercent = Math.round(data.fake_probability * 100);
  const realPercent = Math.round(data.real_probability * 100);

  if (progressFake) {
    progressFake.style.width = `${fakePercent}%`;
  }
  if (progressReal) {
    progressReal.style.width = `${realPercent}%`;
  }
  if (progressFakeText) progressFakeText.textContent = `${fakePercent}%`;
  if (progressRealText) progressRealText.textContent = `${realPercent}%`;

  const explanationCopy = document.getElementById('explanation-copy');
  const analysis = data.analysis || {};
  const featureList = document.getElementById('feature-list');
  if (explanationCopy) {
    explanationCopy.textContent = data.top_features?.length
      ? `The terms below received the strongest weights in the selected ${data.model_name} model for this prediction. They explain model behavior, not factual verification.`
      : 'This model does not expose interpretable feature weights for this prediction.';
  }
  renderFeatureImportance(featureList, data.explainability?.important_features || data.top_features || []);
  renderSourceDetails(data.source || articleSource);
  renderTextAnalysis(analysis);

  resultSection.classList.remove('hidden');
  resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderList(list, items) {
  if (!list) return;
  list.replaceChildren();
  items.forEach((item) => {
    const entry = document.createElement('li');
    entry.textContent = item;
    list.append(entry);
  });
  if (!items.length) {
    const entry = document.createElement('li');
    entry.textContent = 'No items detected.';
    list.append(entry);
  }
}

function renderFeatureImportance(list, features) {
  if (!list) return;
  list.replaceChildren();
  const maximum = Math.max(0, ...features.map((feature) => Number(feature.score) || 0));
  features.forEach((feature) => {
    const item = document.createElement('li');
    item.className = `feature-item ${feature.direction === 'Positive' ? 'feature-positive' : 'feature-negative'}`;
    const label = document.createElement('span');
    label.className = 'feature-label';
    label.textContent = `${feature.term} · ${feature.effect || feature.direction}`;
    const track = document.createElement('span');
    track.className = 'feature-track';
    const bar = document.createElement('i');
    bar.style.width = `${maximum ? Math.max(2, Number(feature.score) / maximum * 100) : 0}%`;
    track.append(bar);
    item.append(label, track);
    list.append(item);
  });
  if (!features.length) {
    const item = document.createElement('li');
    item.textContent = 'The current model does not expose feature coefficients.';
    list.append(item);
  }
}

function renderSourceDetails(source) {
  const fields = {
    'source-title': source.title,
    'source-publisher': source.site_name,
    'source-author': source.author,
    'source-published': source.published_at,
    'source-url': source.canonical_url,
  };
  Object.entries(fields).forEach(([id, value]) => {
    const element = document.getElementById(id);
    if (element) element.textContent = value || (id === 'source-url' ? 'Text input' : 'Not provided');
  });
}

function renderTextAnalysis(analysis) {
  if (!analysis || !Object.keys(analysis).length) return;
  document.getElementById('analysis-word-count').textContent = analysis.word_count ?? 0;
  document.getElementById('analysis-character-count').textContent = analysis.character_count ?? 0;
  document.getElementById('analysis-sentence-count').textContent = analysis.sentence_count ?? 0;
  document.getElementById('analysis-paragraph-count').textContent = analysis.paragraph_count ?? 0;
  document.getElementById('analysis-average-sentence').textContent = analysis.average_sentence_length ?? 0;
  document.getElementById('analysis-read-time').textContent = `${analysis.estimated_read_minutes ?? 0} min`;
  document.getElementById('analysis-readability').textContent = analysis.readability_score ?? 'N/A';
  document.getElementById('analysis-sentiment').textContent = analysis.sentiment || 'Unknown';
  document.getElementById('language-result').textContent = analysis.supported_for_prediction
    ? `${analysis.language} detected. This language is supported by the current classifier.`
    : `${analysis.language} detected. The current classifier supports English articles only.`;
  renderList(document.getElementById('keyword-list'), (analysis.keywords || []).map((item) => `${item.word} · TF-IDF ${item.score}`));
  Object.entries({
    'entity-people': analysis.entities?.people || [],
    'entity-organizations': analysis.entities?.organizations || [],
    'entity-locations': analysis.entities?.locations || [],
    'entity-dates': analysis.entities?.dates || [],
  }).forEach(([id, values]) => renderList(document.getElementById(id), values));
  document.getElementById('entity-method-note').textContent = analysis.entity_method || '';
  ['positive', 'neutral', 'negative'].forEach((sentiment) => {
    const percentage = analysis.sentiment_percentages?.[sentiment] ?? 0;
    document.getElementById(`sentiment-${sentiment}-value`).textContent = `${percentage}%`;
    document.getElementById(`sentiment-${sentiment}-bar`).style.width = `${percentage}%`;
  });
}

function setLoading(isLoading) {
  if (submitBtn) {
    submitBtn.disabled = isLoading;
    submitBtn.textContent = isLoading ? 'Analyzing...' : 'Check News';
  }
  if (loadingPanel) {
    loadingPanel.classList.toggle('hidden', !isLoading);
  }
}

if (form) {
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const text = textarea.value;
    const error = validateInput(text);

    if (error) {
      setValidation(error);
      return;
    }

    setValidation('');
    setLoading(true);

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ news: text, source: articleSource, save_history: localStorage.getItem('verifact-save-history') !== 'false' })
      });

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(result.error || 'Prediction failed.');
      }

      renderPrediction(result);
      showToast('Prediction completed successfully.');
    } catch (error) {
      setValidation(error.message || 'Something went wrong.');
      showToast(error.message || 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  });
}

if (clearBtn && textarea) {
  clearBtn.addEventListener('click', () => {
    textarea.value = '';
    articleSource = {};
    lastPrediction = null;
    setValidation('');
    charCounter.textContent = '0 / 20000';
    textarea.focus();
  });
}

if (anotherBtn) {
  anotherBtn.addEventListener('click', () => {
    if (textarea) textarea.value = '';
    articleSource = {};
    lastPrediction = null;
    setValidation('');
    resultSection.classList.add('hidden');
    if (textarea) textarea.focus();
    window.location.href = '/check';
  });
}

summarizeButton?.addEventListener('click', async () => {
  const output = document.getElementById('summary-result');
  summarizeButton.disabled = true;
  summarizeButton.textContent = 'Summarizing...';
  try {
    const response = await fetch('/api/summarize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ news: textarea.value }),
    });
    const result = await response.json();
    if (!response.ok || !result.success) throw new Error(result.error || 'Could not summarize this article.');
    output.textContent = result.summary || 'No summary could be generated from this text.';
    if (lastPrediction) lastPrediction.summary = result.summary;
  } catch (error) {
    output.textContent = error.message || 'Could not summarize this article.';
  } finally {
    summarizeButton.disabled = false;
    summarizeButton.textContent = 'Generate Summary';
  }
});

downloadReportButton?.addEventListener('click', async () => {
  if (!lastPrediction) return;
  downloadReportButton.disabled = true;
  try {
    const response = await fetch('/api/report.pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...lastPrediction, news: textarea.value, source: articleSource }),
    });
    if (!response.ok) {
      const result = await response.json();
      throw new Error(result.error || 'Could not generate the report.');
    }
    const reportUrl = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = reportUrl;
    link.download = 'factcheck-ai-report.pdf';
    link.click();
    URL.revokeObjectURL(reportUrl);
  } catch (error) {
    setValidation(error.message || 'Could not generate the report.');
  } finally {
    downloadReportButton.disabled = false;
  }
});
