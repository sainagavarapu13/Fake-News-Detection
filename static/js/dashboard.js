const dashboardData = window.dashboardData || {
  application_stats: {
    total_predictions: 0,
    real_predictions: 0,
    fake_predictions: 0,
    average_confidence: 0,
  },
  prediction_distribution: { REAL: 0, FAKE: 0 },
  metrics: { results: [] },
  prediction_trends: { labels: [], real: [], fake: [] },
  confidence_distribution: { labels: [], counts: [] },
  top_keywords: [],
  feature_importance: [],
};

const predictionLabels = ['REAL', 'FAKE'];
const predictionValues = [
  dashboardData.prediction_distribution.REAL || 0,
  dashboardData.prediction_distribution.FAKE || 0,
];

const modelResults = dashboardData.metrics.results || [];
const modelLabels = modelResults.map((item) => item.model);
const accuracyValues = modelResults.map((item) => item.accuracy || 0);
const precisionValues = modelResults.map((item) => item.precision || 0);
const recallValues = modelResults.map((item) => item.recall || 0);
const f1Values = modelResults.map((item) => item.f1_score || 0);
const bestModel = modelResults.find((item) => item.model === dashboardData.metrics.best_model) || modelResults[0];

function showEmptyChart(canvasId, message) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;

  const panel = canvas.closest('.dashboard-chart-wrap');
  if (!panel) return;

  canvas.style.display = 'none';

  if (!panel.querySelector('.empty-chart')) {
    const emptyState = document.createElement('div');
    emptyState.className = 'empty-chart';
    emptyState.textContent = message;
    panel.appendChild(emptyState);
  }
}

if (predictionValues.every((value) => Number(value) === 0)) {
  showEmptyChart('predictionChart', 'No prediction data available yet.');
}

if (modelResults.length === 0) {
  showEmptyChart('modelChart', 'Model comparison data will appear after training.');
}

if (modelResults.length === 0) {
  showEmptyChart('performanceChart', 'Performance metrics will appear after training.');
}

const hasPredictionData = predictionValues.some((value) => Number(value) > 0);
const hasModelData = modelResults.length > 0;
const predictionTrends = dashboardData.prediction_trends || { labels: [], real: [], fake: [] };
const confidenceDistribution = dashboardData.confidence_distribution || { labels: [], counts: [] };
const topKeywords = dashboardData.top_keywords || [];
const featureImportance = dashboardData.feature_importance || [];

if (hasPredictionData) {
  new Chart(document.getElementById('predictionChart'), {
    type: 'doughnut',
    data: {
      labels: predictionLabels,
      datasets: [{
        data: predictionValues,
        backgroundColor: ['#16A34A', '#DC2626'],
        borderWidth: 0,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '70%',
      plugins: {
        legend: { display: false }
      }
    }
  });
}

if (hasModelData) {
  new Chart(document.getElementById('modelChart'), {
    type: 'bar',
    data: {
      labels: modelLabels,
      datasets: [
        { label: 'Accuracy', data: accuracyValues, backgroundColor: '#5E82F2' },
        { label: 'Precision', data: precisionValues, backgroundColor: '#38B8A1' },
        { label: 'Recall', data: recallValues, backgroundColor: '#63C894' },
        { label: 'F1', data: f1Values, backgroundColor: '#F18A86' }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          max: 1,
          grid: { color: '#edf1f7' },
          ticks: { color: '#75839b', font: { size: 9 }, callback: (value) => `${Math.round(value * 100)}%` }
        },
        x: { grid: { display: false }, ticks: { color: '#5d6c85', font: { size: 9 } } }
      },
      plugins: { legend: { labels: { color: '#5d6c85', boxWidth: 8, font: { size: 9 } } } }
    }
  });

  new Chart(document.getElementById('performanceChart'), {
    type: 'radar',
    data: {
      labels: ['Accuracy', 'Precision', 'Recall', 'F1'],
      datasets: [{
        label: 'Scores',
        data: [
          bestModel?.accuracy || 0,
          bestModel?.precision || 0,
          bestModel?.recall || 0,
          bestModel?.f1_score || 0,
        ],
        backgroundColor: 'rgba(75, 173, 144, 0.2)',
        borderColor: '#35a982',
        pointBackgroundColor: '#35a982',
        pointRadius: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { r: { beginAtZero: true, max: 1, ticks: { display: false }, grid: { color: '#e7edf5' }, pointLabels: { color: '#65748d', font: { size: 9 } } } },
      plugins: { legend: { display: false } }
    }
  });
}

if (predictionTrends.labels?.length && [...(predictionTrends.real || []), ...(predictionTrends.fake || [])].some((value) => Number(value) > 0)) {
  new Chart(document.getElementById('predictionTrendChart'), {
    type: 'line',
    data: {
      labels: predictionTrends.labels,
      datasets: [
        { label: 'Real', data: predictionTrends.real, borderColor: '#168a6b', backgroundColor: 'rgba(22,138,107,.12)', tension: .3, fill: true },
        { label: 'Fake', data: predictionTrends.fake, borderColor: '#d75b61', backgroundColor: 'rgba(215,91,97,.1)', tension: .3, fill: true },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, ticks: { precision: 0, color: '#75839b' }, grid: { color: '#edf1f7' } },
        x: { grid: { display: false }, ticks: { color: '#75839b' } },
      },
      plugins: { legend: { labels: { color: '#5d6c85', boxWidth: 9, font: { size: 10 } } } },
    },
  });
} else {
  showEmptyChart('predictionTrendChart', 'No prediction activity in the last seven days.');
}

if (confidenceDistribution.counts?.some((value) => Number(value) > 0)) {
  new Chart(document.getElementById('confidenceChart'), {
    type: 'bar',
    data: {
      labels: confidenceDistribution.labels,
      datasets: [{ label: 'Predictions', data: confidenceDistribution.counts, backgroundColor: ['#a7b6c9', '#86aabd', '#5ba99c', '#3a9a86', '#247a73'], borderRadius: 4 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, ticks: { precision: 0, color: '#75839b' }, grid: { color: '#edf1f7' } },
        x: { grid: { display: false }, ticks: { color: '#75839b', maxRotation: 0 } },
      },
      plugins: { legend: { display: false } },
    },
  });
} else {
  showEmptyChart('confidenceChart', 'Confidence ranges appear after predictions are saved.');
}

if (topKeywords.length) {
  new Chart(document.getElementById('keywordChart'), {
    type: 'bar',
    data: {
      labels: topKeywords.map((item) => item.word),
      datasets: [{ label: 'Articles', data: topKeywords.map((item) => item.count), backgroundColor: '#5882da', borderRadius: 4 }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { beginAtZero: true, ticks: { precision: 0, color: '#75839b' }, grid: { color: '#edf1f7' } },
        y: { grid: { display: false }, ticks: { color: '#5d6c85' } },
      },
      plugins: { legend: { display: false } },
    },
  });
} else {
  showEmptyChart('keywordChart', 'Keywords appear after analyzed articles are saved.');
}

if (featureImportance.length) {
  new Chart(document.getElementById('featureImportanceChart'), {
    type: 'bar',
    data: {
      labels: featureImportance.map((item) => item.term),
      datasets: [
        { label: 'Supports prediction', data: featureImportance.map((item) => item.supporting_impact), backgroundColor: '#279474', borderRadius: 3 },
        { label: 'Opposes prediction', data: featureImportance.map((item) => item.opposing_impact), backgroundColor: '#d97761', borderRadius: 3 },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { beginAtZero: true, stacked: true, grid: { color: '#edf1f7' }, ticks: { color: '#75839b' } },
        y: { stacked: true, grid: { display: false }, ticks: { color: '#5d6c85' } },
      },
      plugins: { legend: { labels: { color: '#5d6c85', boxWidth: 8, font: { size: 9 } } } },
    },
  });
} else {
  showEmptyChart('featureImportanceChart', 'Feature contributions appear when the model exposes them.');
}
