const historySearch = document.getElementById('history-search');
const historyFilter = document.getElementById('history-filter');
const historyList = document.getElementById('history-list');
const historyEmptyState = document.getElementById('history-empty-state');

if (historyList && historySearch && historyFilter) {
  const items = Array.from(historyList.querySelectorAll('.history-item'));

  function filterHistory() {
    const query = historySearch.value.trim().toLowerCase();
    const filter = historyFilter.value;
    let visibleCount = 0;

    items.forEach((item) => {
      const text = item.textContent.toLowerCase();
      const prediction = item.querySelector('.badge')?.textContent || '';
      const matchesQuery = !query || text.includes(query);
      const matchesFilter = filter === 'all' || prediction.toLowerCase() === filter;
      const shouldShow = matchesQuery && matchesFilter;
      item.style.display = shouldShow ? 'table-row' : 'none';
      if (shouldShow) visibleCount += 1;
    });

    if (historyEmptyState) {
      const hasEntries = visibleCount > 0;
      historyEmptyState.classList.toggle('hidden', hasEntries);
      historyList.classList.toggle('hidden', !hasEntries && items.length > 0);
    }
  }

  historySearch.addEventListener('input', filterHistory);
  historyFilter.addEventListener('change', filterHistory);
  filterHistory();
}
