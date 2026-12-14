(() => {
  try {
    const theme = localStorage.getItem('ar.theme');
    if (!document.documentElement.dataset.theme && (theme === 'dark' || theme === 'light')) document.documentElement.dataset.theme = theme;
  } catch (_) {}
  const host = document.querySelector('.sidebar');
  if (!host) return;
  const collab = location.pathname.startsWith('/collab');
  const switcher = document.createElement('section');
  switcher.className = 'mode-switcher';
  switcher.innerHTML = `<div class="mode-option ${collab ? 'selected' : 'assistant-card'}"><a class="mode-link" href="/collab"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5h16v11H9l-5 4zM12 8v6m-3-3h6"/></svg><span>科研助理</span></a><button class="mode-new" type="button" aria-label="新建科研助理对话">+</button></div>
    <a class="mode-option ${collab ? '' : 'selected'}" href="/"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6M10 3v6L5 19a1.5 1.5 0 0 0 1.3 2h11.4a1.5 1.5 0 0 0 1.3-2L14 9V3M8 15h8"/></svg><span>自动研究</span></a>`;
  const brand = host.querySelector('.brand-row');
  if (brand) brand.after(switcher);
  else host.prepend(switcher);
  function navigate(url) {
    try { localStorage.setItem('ar.theme', document.documentElement.dataset.theme || localStorage.getItem('ar.theme') || 'light'); } catch (_) {}
    try { sessionStorage.setItem('ar.lastPage', location.href); } catch (_) {}
    location.href = url;
  }
  switcher.querySelectorAll('a').forEach(a => a.addEventListener('click', e => {
    e.preventDefault();
    navigate(a.getAttribute('href'));
  }));
  switcher.querySelector('.mode-new').onclick = () => navigate('/collab?new=1');

  const history = document.createElement('section');
  history.className = 'history-panel';
  history.innerHTML = `<div class="history-title">历史</div><div class="history-head"><div class="history-pills"><button type="button" class="active" data-kind="sessions">对话</button><button type="button" data-kind="tasks">任务</button></div><button class="history-all" type="button">查看全部 →</button></div><div class="history-notice" role="status"></div><div class="history-items" aria-live="polite"><div class="history-empty">还没有任务<br>—— 从「自动研究」开始一个。</div></div>`;
  host.append(history);
  const items = history.querySelector('.history-items');
  let kind = collab ? 'sessions' : 'tasks', sessions = [], tasks = [], showAll = false, query = '', loading = false;
  const key = dir => String(dir || '').replace(/\\/g, '/').replace(/^.*\/AutoResearch\//i, '').replace(/^\.\//, '').replace(/\/+$/, '').toLowerCase();
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  async function load() {
    if (loading) return;
    loading = true;
    const failed = [];
    const read = async url => {
      try {
        const response = await fetch(url);
        if (!response.ok) throw Error('HTTP ' + response.status);
        return await response.json();
      } catch (_) { failed.push(url.split('?')[0]); return null; }
    };
    const urls = ['/api/session/list', '/api/task/list', '/api/recent?limit=40'];
    const values = await Promise.all(urls.map(read));
    if (values[0]) sessions = values[0].sessions || [];
    const recent = values[2]?.runs || [];
    const merged = new Map();
    const taskRows = await Promise.all((values[1]?.tasks || []).map(async t => {
      if (t.out_dir) return t;
      return {...t, ...await read('/api/task?id=' + encodeURIComponent(t.id))};
    }));
    for (const t of taskRows) merged.set(key(t.out_dir) || t.id, {...t, dir:t.out_dir || '', label:t.topic || t.id});
    for (const r of recent) if (!merged.has(key(r.dir))) merged.set(key(r.dir), {...r, label:r.title || r.name || r.dir});
    tasks = [...merged.values()].filter(x => x.dir || x.id);
    history.querySelector('.history-notice').textContent = failed.length ? '部分历史读取失败，可点刷新重试：' + [...new Set(failed)].join('、') : '';
    loading = false;
    render();
  }
  function render() {
    history.querySelectorAll('.history-pills button').forEach(tab => tab.classList.toggle('active', tab.dataset.kind === kind));
    const rows = (kind === 'sessions' ? sessions : tasks).filter(row => !query || JSON.stringify(row).toLowerCase().includes(query));
    if (!rows.length) { items.innerHTML = '<div class="history-empty">还没有任务<br>—— 从「自动研究」开始一个。</div>'; return; }
    items.innerHTML = rows.slice(0, showAll ? rows.length : 12).map(row => {
      const id = kind === 'sessions' ? row.id : (row.dir || row.id);
      const label = kind === 'sessions' ? (row.topic || '（未命名会话）') : (row.label || row.topic || row.dir || row.id);
      const sub = kind === 'sessions' ? (row.state || '') : (row.status || row.dir || '产物');
      return `<button type="button" class="history-row" data-id="${esc(id)}" data-kind="${kind}"><b>${esc(label)}</b><small>${esc(sub)}</small></button>`;
    }).join('');
    items.querySelectorAll('.history-row').forEach(button => button.onclick = () => {
      if (button.dataset.kind === 'sessions') location.href = '/collab?session=' + encodeURIComponent(button.dataset.id);
      else if (!tasks.find(t => (t.dir || t.id) === button.dataset.id)?.dir) location.href = '/?task=' + encodeURIComponent(button.dataset.id);
      else if (collab) location.href = '/?dir=' + encodeURIComponent(button.dataset.id);
      else document.dispatchEvent(new CustomEvent('ar:open-run', {detail:{dir:button.dataset.id}}));
    });
  }
  history.querySelectorAll('.history-pills [data-kind]').forEach(button => button.onclick = () => {
    kind = button.dataset.kind;
    render();
  });
  history.querySelector('.history-all').onclick = () => {
    showAll = !showAll;
    history.querySelector('.history-all').textContent = showAll ? '收起 ↑' : '查看全部 →';
    render();
  };
  document.querySelector('#workspaceSearchInput, #collabHistorySearch')?.addEventListener('input', e => {
    query = e.target.value.trim().toLowerCase();
    render();
  });
  document.querySelector('#refreshRuns, #collabHistoryRefresh')?.addEventListener('click', load);
  document.addEventListener('ar:refresh-history', load);
  load();
  setInterval(load, 15000);
})();
