/* sow-v1.1 console.
   Plain ES modules-free JS so the app can be served straight off disk with no build. */
'use strict';

const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

const state = {
  accounts: [], hfTokens: [], datasources: [], scripts: [], trainers: [], jobs: [],
  // Accounts are expanded by default, so what is tracked is the exceptions the user
  // collapsed. acctPanel keeps each panel's rendered html across re-renders, because a
  // re-render throws the panels' DOM away and only the clicked account would reload.
  acctCollapsed: new Set(), acctPanel: {}, acctLoading: new Set(),
  acctView: {},                         // accountId -> 'notebooks' | 'datasets' | 'sessions'
  // What the server already knows is running, accountId -> [session]. Read from the
  // database in one cheap call, so it is on screen before the Kaggle scan starts.
  acctRunning: {},
  acctVis: {},                          // accountId -> 'all' | 'private' | 'public'
  currentScript: null, pollTimer: null, modalTimer: null, logTimer: null,
};

/* ── api ────────────────────────────────────────────────────────────────── */

async function api(path, opts = {}) {
  const res = await fetch(path, {
    credentials: 'same-origin',
    headers: opts.body ? { 'Content-Type': 'application/json' } : {},
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const text = await res.text();
  let data = text;
  try { data = JSON.parse(text); } catch { /* plain text endpoints */ }
  if (!res.ok) {
    if (res.status === 401) { showLogin(); throw new Error('phiên đăng nhập đã hết hạn'); }
    throw new Error((data && data.detail) || text || `HTTP ${res.status}`);
  }
  return data;
}

/* ── ui helpers ─────────────────────────────────────────────────────────── */

function toast(msg, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $('#toasts').append(el);
  setTimeout(() => el.remove(), kind === 'err' ? 7000 : 3500);
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function fmtBytes(n) {
  if (!n && n !== 0) return '—';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0; let v = Number(n);
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}

function fmtTime(t) {
  if (!t) return '—';
  const d = typeof t === 'number' ? new Date(t * 1000) : new Date(t);
  if (isNaN(d)) return '—';
  return d.toLocaleString('vi-VN', { hour12: false });
}

function ago(t) {
  if (!t) return '';
  const d = typeof t === 'number' ? new Date(t * 1000) : new Date(t);
  const s = (Date.now() - d.getTime()) / 1000;
  if (s < 60) return 'vừa xong';
  if (s < 3600) return `${Math.floor(s / 60)} phút trước`;
  if (s < 86400) return `${Math.floor(s / 3600)} giờ trước`;
  return `${Math.floor(s / 86400)} ngày trước`;
}

function statusPill(status) {
  const s = String(status || '').toLowerCase();
  const cls = { running: 'run', queued: 'run', pushed: 'run', pending: 'warn',
                complete: 'ok', done: 'ok', error: 'err', paused: 'warn',
                cancelled: 'off', stopped: 'off' }[s] || 'off';
  return `<span class="pill ${cls}"><span class="dot"></span>${esc(status || '—')}</span>`;
}

function modal(title, body) {
  closeModal();
  $('#modal-title').textContent = title;
  $('#modal-body').textContent = body;
  $('#modal').classList.remove('hidden');
}

/* A modal that keeps re-reading its source while it is open. Used for the live session
   log: a training session is watched for minutes at a time, and pressing refresh by hand
   every fifteen seconds is not watching. */
function liveModal(title, load, everyMs = 15000) {
  closeModal();
  $('#modal-title').textContent = title;
  $('#modal-body').textContent = 'đang tải…';
  $('#modal').classList.remove('hidden');
  const tick = async () => {
    if ($('#modal').classList.contains('hidden')) return closeModal();
    try {
      const el = $('#modal-body');
      const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 40;
      el.textContent = await load();
      if (atBottom) el.scrollTop = el.scrollHeight;   // follow the tail, unless scrolled up
    } catch (e) { $('#modal-body').textContent = `lỗi khi tải: ${e.message}`; }
  };
  tick();
  state.modalTimer = setInterval(tick, everyMs);
}

function closeModal() {
  clearInterval(state.modalTimer);
  state.modalTimer = null;
}

async function guard(btn, fn) {
  const old = btn && btn.textContent;
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spin"></span>'; }
  try { return await fn(); }
  catch (e) { toast(e.message, 'err'); }
  finally { if (btn) { btn.disabled = false; btn.textContent = old; } }
}

/* ── system log tab ─────────────────────────────────────────────────────── */

async function refreshAppLog() {
  const pane = $('#tab-logs');
  if (!pane || !pane.classList.contains('active')) return;
  try {
    const level = $('#log-level').value;
    const q = $('#log-q').value.trim();
    const limit = $('#log-limit').value || 300;
    const qs = new URLSearchParams({ limit });
    if (level) qs.set('level', level);
    if (q) qs.set('q', q);
    const d = await api(`/api/logs?${qs}`);
    const out = $('#log-out');
    const atBottom = out.scrollTop + out.clientHeight >= out.scrollHeight - 40;
    out.innerHTML = d.lines.map((ln) => {
      const cls = / ERROR | CRITICAL /.test(ln) ? 'log-line-error'
        : / WARNING /.test(ln) ? 'log-line-warn' : '';
      return `<span class="${cls}">${esc(ln)}</span>`;
    }).join('\n') || '(chưa có dòng nào khớp)';
    if (atBottom) out.scrollTop = out.scrollHeight;
    $('#log-path').textContent = `${d.path} · mức ${d.level} · ${d.lines.length} dòng`;
    renderOrchCard(await api('/api/orchestrator'));
  } catch (e) { $('#log-out').textContent = `không đọc được log: ${e.message}`; }
}

function renderOrchCard(o) {
  const st = o.settings || {};
  const bad = !o.healthy;
  $('#orch-card').innerHTML = `
    <div class="row wrap" style="align-items:center;gap:14px">
      <span class="pill ${bad ? 'err' : 'ok'}"><span class="dot"></span>
        ${o.running ? (o.healthy ? 'vòng lặp khoẻ' : 'vòng lặp treo?') : 'vòng lặp đã dừng'}</span>
      <span class="muted small">tick #${o.ticks ?? 0} ·
        lần cuối ${o.last_tick_at ? fmtTime(o.last_tick_at) : '—'}
        (${o.seconds_since_last_tick ?? '—'}s trước, ${o.last_tick_duration_s ?? '—'}s,
         ${o.last_tick_jobs ?? 0} job) ·
        chu kỳ ${Math.round((o.interval_sec || 600) / 60)} phút</span>
      <button class="ghost tiny" id="orch-kick">Chạy một vòng ngay</button>
    </div>
    <div class="muted small mono">mirror ckpt ${st.mirror_every_min}m ·
      heartbeat ${st.heartbeat_min}m · báo treo sau ${st.stall_after_min}m ·
      chạy từ ${Math.round(st.min_gpu_hours * 60)}m quota (trừ ${st.setup_min}m cài đặt) ·
      session tối đa ${st.session_max_min}m · dừng sau ${st.idle_sessions_stop} session không tiến</div>
    ${o.last_error ? `<div class="err">${esc(o.last_error)}</div>` : ''}`;
  const btn = $('#orch-kick');
  if (btn) btn.addEventListener('click', (e) => guard(e.target, async () => {
    renderOrchCard(await api('/api/orchestrator/tick', { method: 'POST' }));
    toast('đã yêu cầu chạy một vòng', 'ok');
  }));
}

['#log-refresh', '#log-level'].forEach((sel) => {
  const el = $(sel);
  if (el) el.addEventListener(sel === '#log-refresh' ? 'click' : 'change', refreshAppLog);
});
if ($('#log-q')) {
  let t = null;
  $('#log-q').addEventListener('input', () => { clearTimeout(t); t = setTimeout(refreshAppLog, 400); });
}

/* ── auth ───────────────────────────────────────────────────────────────── */

function showLogin() {
  $('#app').classList.add('hidden');
  $('#login').classList.remove('hidden');
  clearInterval(state.pollTimer);
}

async function boot() {
  const me = await api('/api/me');
  if (!me.user) return showLogin();
  $('#login').classList.add('hidden');
  $('#app').classList.remove('hidden');
  $('#whoami').textContent = me.user;
  const o = me.orchestrator || {};
  $('#orch-state').className = `pill ${o.running ? 'run' : 'err'}`;
  $('#orch-state').innerHTML =
    `<span class="dot"></span>theo dõi mỗi ${Math.round((o.interval_sec || 600) / 60)} phút`;
  await refreshAll();
  clearInterval(state.pollTimer);
  // The orchestrator ticks server-side; this only re-reads what it already wrote.
  state.pollTimer = setInterval(() => {
    refreshJobs().catch(() => {});
    // The accounts screen's fast answer comes out of the same database, so keeping it
    // live adds a query and no Kaggle traffic at all.
    if ($('#tab-accounts').classList.contains('active')) {
      refreshRunning().then(() => renderAccounts({ load: false })).catch(() => {});
    }
  }, 20000);
  clearInterval(state.logTimer);
  state.logTimer = setInterval(() => {
    if ($('#log-auto') && $('#log-auto').checked) refreshAppLog();
  }, 15000);
}

$('#login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  $('#login-err').textContent = '';
  try {
    await api('/api/login', { method: 'POST',
      body: { username: f.get('username'), password: f.get('password') } });
    e.target.reset();
    await boot();
  } catch (err) { $('#login-err').textContent = err.message; }
});

$('#logout').addEventListener('click', async () => {
  await api('/api/logout', { method: 'POST' });
  showLogin();
});

$('#pw-change').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const err = $('.err', e.target);
  err.textContent = '';
  try {
    await api('/api/password', { method: 'POST', body: {
      current_password: f.get('current_password'),
      new_password: f.get('new_password'),
      confirm_password: f.get('confirm_password'),
    } });
    e.target.reset();
    toast('đã đổi mật khẩu — các phiên khác đã bị đăng xuất', 'ok');
  } catch (ex) { err.textContent = ex.message; }
});

/* ── tabs ───────────────────────────────────────────────────────────────── */

$$('.tab').forEach((b) => b.addEventListener('click', () => {
  $$('.tab').forEach((x) => x.classList.toggle('active', x === b));
  $$('.tabpane').forEach((p) => p.classList.toggle('active', p.id === `tab-${b.dataset.tab}`));
  if (b.dataset.tab === 'accounts') reopenAccounts();
  if (b.dataset.tab === 'infer') refreshInfer();
  if (b.dataset.tab === 'logs') refreshAppLog();
}));

$('#modal-close').addEventListener('click', () => {
  closeModal(); $('#modal').classList.add('hidden');
});
$('#modal').addEventListener('click', (e) => {
  if (e.target.id === 'modal') { closeModal(); $('#modal').classList.add('hidden'); }
});

$$('[data-close]').forEach((b) =>
  b.addEventListener('click', () => b.closest('form').classList.add('hidden')));

/* ── refresh ────────────────────────────────────────────────────────────── */

async function refreshAll() {
  const [accounts, hf, ds, scripts, trainers] = await Promise.all([
    api('/api/accounts'), api('/api/hf-tokens'), api('/api/datasources'),
    api('/api/scripts'), api('/api/trainers'),
    refreshRunning(),                   // stores into state itself, so it has no slot here
  ]);
  Object.assign(state, { accounts, hfTokens: hf, datasources: ds, scripts, trainers });
  renderAccounts();
  renderHfTokens();
  renderDatasources();
  renderScriptPicker();
  renderJobForm();
  await refreshJobs();
}

/* ── 1. accounts ────────────────────────────────────────────────────────── */

/* The sessions this server launched and is still polling, straight out of its database:
   no Kaggle traffic, so it answers in milliseconds. A panel's own Kaggle scan is the
   authority — it also sees sessions started outside this server — but costs a
   kernels/list plus a status per notebook, and on a slow day that is a minute per
   account, long enough that the screen reads as broken. This paints the answer first and
   the scan refines it. */
async function refreshRunning() {
  try {
    const d = await api('/api/running-sessions');
    const by = {};
    (d.items || []).forEach((r) => { (by[r.account_id] = by[r.account_id] || []).push(r); });
    state.acctRunning = by;
  } catch { /* the panel's own scan still reports; a stale pill is not worth a toast */ }
}

$('#acct-add-btn').addEventListener('click', () => $('#acct-add').classList.toggle('hidden'));

/* The export carries live KGAT_ tokens, so it is worth one deliberate click. Navigation
   (not api()) is what saves the file: the endpoint answers with Content-Disposition and
   same-origin navigation carries the session cookie with it. */
function downloadAccounts(fmt) {
  if (!confirm('File export chứa token KGAT_ gốc của mọi tài khoản — '
             + 'chỉ lưu ở nơi an toàn. Tiếp tục?')) return;
  const a = document.createElement('a');
  a.href = `/api/accounts/export?fmt=${fmt}`;
  a.download = '';                    // save it, never navigate; name comes from the server
  document.body.append(a); a.click(); a.remove();
  toast('đang tải file export…');
}
$('#acct-export-csv').addEventListener('click', () => downloadAccounts('csv'));
$('#acct-export-json').addEventListener('click', () => downloadAccounts('json'));

$('#acct-add').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const err = $('.err', e.target);
  err.textContent = '';
  try {
    await api('/api/accounts', { method: 'POST', body: {
      label: f.get('label'), token: f.get('token').trim(),
      username: f.get('username') || undefined } });
    e.target.reset(); e.target.classList.add('hidden');
    toast('đã thêm tài khoản', 'ok');
    await refreshAll();
  } catch (ex) { err.textContent = ex.message; }
});

$('#acct-refresh').addEventListener('click', (e) => guard(e.target, async () => {
  await Promise.all(state.accounts.map((a) =>
    api(`/api/accounts/${a.id}/sync`, { method: 'POST' }).catch(() => null)));
  state.accounts = await api('/api/accounts');
  renderAccounts();
  toast('đã đồng bộ quota', 'ok');
}));

/* `load` off repaints from what is already in hand without asking Kaggle for anything.
   That is what the 20-second poll wants: the pills and the known sessions move, and a
   panel whose scan failed is not silently retried every 20 seconds. */
function renderAccounts({ load = true } = {}) {
  const wrap = $('#accounts-list');
  if (!state.accounts.length) {
    wrap.innerHTML = '<div class="card empty">Chưa có tài khoản Kaggle nào. '
      + 'Thêm một KGAT token để bắt đầu.</div>';
    return;
  }
  wrap.innerHTML = state.accounts.map((a) => {
    const free = a.gpu_free_hours, total = a.gpu_total_hours;
    const pct = total ? Math.min(100, ((a.gpu_used_hours || 0) / total) * 100) : 0;
    const low = free !== undefined && free < 1;
    const open = !state.acctCollapsed.has(a.id);
    return `
    <div class="acct" data-acct="${a.id}">
      <div class="acct-head">
        <button class="ghost tiny" data-toggle="${a.id}">${open ? '▾' : '▸'}</button>
        <div>
          <div class="acct-name">${esc(a.label)}</div>
          <div class="muted small mono">${esc(a.username || 'chưa rõ username')} · ${esc(a.token_masked)}</div>
        </div>
        ${a.enabled ? '' : '<span class="pill off">tắt</span>'}
        ${a.last_error ? `<span class="pill err" title="${esc(a.last_error)}">lỗi</span>` : ''}
        ${(state.acctRunning[a.id] || []).length
          ? `<span class="pill run" title="${esc((state.acctRunning[a.id] || [])
              .map((r) => `${r.ref} · ${r.job_name}`).join('\n'))}"><span class="dot"></span>${
              state.acctRunning[a.id].length > 1
                ? `${state.acctRunning[a.id].length} session đang chạy` : 'đang chạy'}</span>`
          : ''}
        <div class="spacer"></div>
        <div class="quota">
          <div class="small">
            <b class="mono" style="color:${low ? 'var(--err)' : 'var(--fg)'}"
              >${free === undefined ? '—' : free.toFixed(1)}h</b>
            <span class="muted">GPU còn lại / ${total ? total.toFixed(0) : '—'}h</span>
          </div>
          <div class="quota-bar"><div class="quota-fill ${low ? 'low' : ''}" style="width:${pct}%"></div></div>
          <div class="muted small">reset ${esc((a.quota_reset || '').slice(0, 10) || '—')} · đồng bộ ${ago(a.last_sync)}</div>
        </div>
        <button class="ghost tiny" data-sync="${a.id}">Đồng bộ</button>
        <button class="ghost tiny" data-toggle-enabled="${a.id}">${a.enabled ? 'Tắt' : 'Bật'}</button>
        <button class="danger tiny" data-del-acct="${a.id}">Xoá</button>
      </div>
      ${open ? `<div class="acct-body" id="acct-body-${a.id}">
        <div class="subtabs">
          ${['sessions', 'notebooks', 'datasets'].map((v) => `
            <button class="subtab ${(state.acctView[a.id] || 'sessions') === v ? 'active' : ''}"
                    data-view="${v}" data-acct-view="${a.id}">
              ${{ sessions: 'Session đang chạy', notebooks: 'Notebook', datasets: 'Dataset' }[v]}
            </button>`).join('')}
          <div class="spacer"></div>
          <select data-vis="${a.id}" style="width:auto">
            ${[['all', 'tất cả'], ['private', 'chỉ private'], ['public', 'chỉ public']]
              .map(([v, t]) => `<option value="${v}"${(state.acctVis[a.id] || 'all') === v
                ? ' selected' : ''}>${t}</option>`).join('')}
          </select>
        </div>
        <div data-panel="${a.id}">${state.acctPanel[a.id] || firstPaint(a.id)}</div>
      </div>` : ''}
    </div>`;
  }).join('');

  $$('[data-toggle]').forEach((b) => b.addEventListener('click', () => {
    const id = +b.dataset.toggle;
    // Only the collapsed set moves; renderAccounts loads whatever is open and uncached.
    // Expanding drops the cache so it reloads: opening a panel by hand is a request for
    // the state now, not for what it was before it was collapsed.
    if (state.acctCollapsed.has(id)) {
      state.acctCollapsed.delete(id);
      delete state.acctPanel[id];
    } else {
      state.acctCollapsed.add(id);
    }
    renderAccounts();
  }));
  $$('[data-acct-view]').forEach((b) => b.addEventListener('click', () => {
    const id = +b.dataset.acctView;
    state.acctView[id] = b.dataset.view;
    delete state.acctPanel[id];          // the cached html is the previous subtab's
    renderAccounts();
  }));
  $$('[data-vis]').forEach((s) => s.addEventListener('change', () => {
    const id = +s.dataset.vis;
    state.acctVis[id] = s.value;
    delete state.acctPanel[id];
    loadAccountPanel(id);
  }));
  $$('[data-sync]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    await api(`/api/accounts/${b.dataset.sync}/sync`, { method: 'POST' });
    state.accounts = await api('/api/accounts');
    renderAccounts();
  })));
  $$('[data-toggle-enabled]').forEach((b) => b.addEventListener('click', async () => {
    const a = state.accounts.find((x) => x.id === +b.dataset.toggleEnabled);
    try {
      await api(`/api/accounts/${a.id}`, { method: 'PATCH', body: { enabled: !a.enabled } });
      state.accounts = await api('/api/accounts');
      renderAccounts();
    } catch (e) { toast(e.message, 'err'); }
  }));
  $$('[data-del-acct]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Xoá tài khoản này khỏi hệ thống? (không ảnh hưởng tài khoản Kaggle)')) return;
    try {
      await api(`/api/accounts/${b.dataset.delAcct}`, { method: 'DELETE' });
      delete state.acctPanel[+b.dataset.delAcct];
      toast('đã xoá', 'ok'); await refreshAll();
    } catch (e) { toast(e.message, 'err'); }
  }));

  // The html above was rebuilt from scratch, so panels restored from the cache have lost
  // their listeners — bind them again, then fetch whatever is open with nothing cached
  // yet. This is what opens every account on the way in.
  const open = state.accounts.filter((a) => !state.acctCollapsed.has(a.id));
  // Every open panel, not just the restored ones: the first paint has buttons too.
  open.forEach((a) => bindPanelActions(a.id));
  if (load) loadAccountPanels(open.filter((a) => !state.acctPanel[a.id]).map((a) => a.id));
}

/* Entering the tab always expands every account and re-reads the panels: the question
   this screen exists to answer — which account is running right now — goes stale in
   about ten minutes, the length of one session, so last visit's answer is worse than
   none. */
async function reopenAccounts() {
  state.acctCollapsed.clear();
  state.acctPanel = {};
  renderAccounts();                      // with what the last poll knew, so it is instant
  await refreshRunning();                // one database read, then the same paint again
  renderAccounts({ load: false });
}

/* Kaggle has no "list my running sessions" call, so one panel costs a kernels/list plus
   a kernels/status per notebook scanned — thirteen requests. Six accounts opening in the
   same instant is a burst of eighty, which Kaggle answers with 429 and this client does
   not retry. Two accounts at a time keeps the sweep moving without the burst. */
async function loadAccountPanels(ids, limit = 2) {
  const queue = ids.filter((id) => !state.acctLoading.has(id));
  const worker = async () => { while (queue.length) await loadAccountPanel(queue.shift()); };
  await Promise.all(Array.from({ length: Math.min(limit, queue.length) }, worker));
}

async function loadAccountPanel(id) {
  // Guarded: renderAccounts asks for every open account, and it can run again — a sync,
  // a toggle — while the first sweep is still in flight.
  if (state.acctLoading.has(id)) return;
  if (!$(`[data-panel="${id}"]`)) return;
  const view = state.acctView[id] || 'sessions';
  const vis = state.acctVis[id] || 'all';
  $(`[data-panel="${id}"]`).innerHTML = firstPaint(id);
  bindPanelActions(id);
  state.acctLoading.add(id);
  let html, err;
  try {
    if (view === 'sessions')   html = await renderSessions(id);
    if (view === 'notebooks')  html = await renderNotebooks(id, vis);
    if (view === 'datasets')   html = await renderDatasets(id, vis);
  } catch (e) {
    err = e;
  } finally {
    state.acctLoading.delete(id);
  }

  // The subtab may have been switched while this was in flight. What came back answers a
  // question that is no longer on screen, and the panel is still waiting for the new one:
  // whoever switched it hit the loading guard above and moved on, so the ask lands here.
  if ((state.acctView[id] || 'sessions') !== view || (state.acctVis[id] || 'all') !== vis) {
    return loadAccountPanel(id);
  }
  // Looked up again rather than held from before the await: a re-render in the meantime
  // would have replaced the node, and writing to the old one shows nothing.
  const panel = $(`[data-panel="${id}"]`);
  if (!panel) return;
  if (err) {
    // Left uncached, so the next render retries instead of freezing the error in place.
    // And Kaggle is what failed: what the server knows it launched still stands.
    panel.innerHTML = knownTable(id)
      + `<div class="empty" style="color:var(--err)">${esc(err.message)}</div>`;
  } else {
    state.acctPanel[id] = html;
    panel.innerHTML = html;
  }
  bindPanelActions(id);
}

/* One row per session, from either source — the panel's Kaggle scan or the server's own
   record of what it launched. `job` is the run behind the notebook when the server knows
   it: a ref on its own says nothing about how far along the session is. */
function sessionsTable(rows) {
  return `<div class="tablewrap"><table><thead><tr>
      <th>Notebook</th><th>Trạng thái</th><th>Job</th><th>Bắt đầu</th><th></th>
    </tr></thead><tbody>${rows.map((r) => {
      const j = r.job;
      return `
      <tr>
        <td><a href="https://www.kaggle.com/code/${esc(r.ref)}" target="_blank" rel="noopener">${esc(r.ref)}</a></td>
        <td>${statusPill(r.status)}${r.unconfirmed
              ? '<div class="muted small">Kaggle chưa xác nhận</div>' : ''}</td>
        <td>${j ? `${esc(j.job_name)}<div class="muted small mono">s${j.seq}${
                j.step ? ` · step ${j.step.toLocaleString('vi-VN')}` : ''}${
                j.loss ? ` · loss ${Number(j.loss).toFixed(3)}` : ''}</div>`
              : '<span class="muted">không do server này chạy</span>'}</td>
        <td class="muted">${fmtTime(r.when)}<div class="small">${ago(r.when)}</div></td>
        <td class="row">
          ${j ? `<button class="ghost tiny" data-jlog="${j.job_id}">Log trực tiếp</button>` : ''}
          <button class="ghost tiny" data-log="${esc(r.ref)}">Log Kaggle</button>
        </td>
      </tr>`;
    }).join('')}</tbody></table></div>`;
}

/* The sessions the server already knows this account is running — empty for the other
   subtabs, which have nothing to say before their request lands. */
function knownTable(id) {
  const known = (state.acctView[id] || 'sessions') === 'sessions'
    ? (state.acctRunning[id] || []) : [];
  if (!known.length) return '';
  return sessionsTable(known.map((r) => ({ ...r, when: r.started_at, job: r })));
}

/* What a panel shows before its own request lands: the known sessions, so the screen
   answers its question on the first paint instead of after the scan. */
function firstPaint(id) {
  const scanning = (state.acctView[id] || 'sessions') === 'sessions';
  return knownTable(id) + `<div class="empty"><span class="spin"></span> ${
    scanning ? 'đang quét Kaggle để tìm session ngoài hệ thống…' : 'đang tải…'}</div>`;
}

async function renderSessions(id) {
  const d = await api(`/api/accounts/${id}/sessions?scan=12`);
  const seen = new Set(d.running.map((r) => r.ref));
  const rows = d.running.map((r) => ({ ...r, when: r.last_run }))
    .concat((d.known || []).filter((k) => !seen.has(k.ref))
      .map((k) => ({ ...k, when: k.started_at, job: k, unconfirmed: true })));
  const footer = `<div class="muted small">đã kiểm tra ${d.checked} notebook gần nhất${
    d.unreadable ? ` · ${d.unreadable} notebook Kaggle không trả về trạng thái` : ''}</div>`;
  if (!rows.length) {
    return '<div class="empty">Không có session nào đang chạy</div>' + footer;
  }
  return sessionsTable(rows) + footer;
}

async function renderNotebooks(id, vis) {
  const d = await api(`/api/accounts/${id}/notebooks?visibility=${vis}&detail=true&page_size=40`);
  if (!d.items.length) return '<div class="empty">Không có notebook nào</div>';
  return `<div class="tablewrap"><table><thead><tr>
      <th>Notebook</th><th>Hiển thị</th><th>GPU</th><th>Ver</th>
      <th>Chạy gần nhất</th><th>Dataset đính kèm</th><th></th>
    </tr></thead><tbody>${d.items.map((k) => `
      <tr>
        <td><a href="https://www.kaggle.com/code/${esc(k.ref)}" target="_blank" rel="noopener">${esc(k.title || k.ref)}</a>
            <div class="muted small mono">${esc(k.ref)}</div></td>
        <td>${k.is_private === null ? '<span class="muted">—</span>'
              : k.is_private ? '<span class="pill warn">private</span>'
                             : '<span class="pill ok">public</span>'}</td>
        <td>${k.enable_gpu ? '<span class="pill run">GPU</span>' : '<span class="muted">—</span>'}</td>
        <td class="num">${k.version ?? '—'}</td>
        <td class="muted">${fmtTime(k.last_run)}<div class="small">${ago(k.last_run)}</div></td>
        <td class="wrap muted small mono">${(k.datasets || []).map(esc).join('<br>') || '—'}</td>
        <td class="row">
          <button class="ghost tiny" data-log="${esc(k.ref)}">Log</button>
          <button class="danger tiny" data-del-nb="${esc(k.ref)}">Xoá</button>
        </td>
      </tr>`).join('')}</tbody></table></div>`;
}

async function renderDatasets(id, vis) {
  const d = await api(`/api/accounts/${id}/datasets?visibility=${vis}`);
  if (!d.items.length) return '<div class="empty">Không có dataset nào</div>';
  return `<div class="tablewrap"><table><thead><tr>
      <th>Dataset</th><th>Hiển thị</th><th>Kích thước</th><th>Ver</th>
      <th>Cập nhật</th><th></th>
    </tr></thead><tbody>${d.items.map((s) => `
      <tr>
        <td><a href="https://www.kaggle.com/datasets/${esc(s.ref)}" target="_blank" rel="noopener">${esc(s.title || s.ref)}</a>
            <div class="muted small mono">${esc(s.ref)}</div></td>
        <td>${s.is_private ? '<span class="pill warn">private</span>'
                           : '<span class="pill ok">public</span>'}</td>
        <td class="num">${fmtBytes(s.size_bytes)}</td>
        <td class="num">${s.version ?? '—'}</td>
        <td class="muted">${fmtTime(s.last_updated)}<div class="small">${ago(s.last_updated)}</div></td>
        <td><button class="danger tiny" data-del-ds="${esc(s.ref)}">Xoá</button></td>
      </tr>`).join('')}</tbody></table></div>`;
}

function bindPanelActions(id) {
  $$(`[data-panel="${id}"] [data-jlog]`).forEach((b) =>
    b.addEventListener('click', () => liveSessionLog(b.dataset.jlog)));
  $$(`[data-panel="${id}"] [data-log]`).forEach((b) =>
    b.addEventListener('click', (e) => guard(e.target, async () => {
      const [o, s] = b.dataset.log.split('/');
      const txt = await api(`/api/accounts/${id}/notebooks/${o}/${s}/log?tail=400`);
      modal(`log — ${b.dataset.log}`, txt || '(log rỗng)');
    })));
  $$(`[data-panel="${id}"] [data-del-nb]`).forEach((b) =>
    b.addEventListener('click', async () => {
      if (!confirm(`Xoá notebook ${b.dataset.delNb} trên Kaggle? Không thể hoàn tác.`)) return;
      const [o, s] = b.dataset.delNb.split('/');
      try {
        await api(`/api/accounts/${id}/notebooks/${o}/${s}`, { method: 'DELETE' });
        toast('đã xoá notebook', 'ok'); loadAccountPanel(id);
      } catch (e) { toast(e.message, 'err'); }
    }));
  $$(`[data-panel="${id}"] [data-del-ds]`).forEach((b) =>
    b.addEventListener('click', async () => {
      if (!confirm(`Xoá dataset ${b.dataset.delDs} trên Kaggle? Không thể hoàn tác.`)) return;
      const [o, s] = b.dataset.delDs.split('/');
      try {
        await api(`/api/accounts/${id}/datasets/${o}/${s}`, { method: 'DELETE' });
        toast('đã xoá dataset', 'ok'); loadAccountPanel(id);
      } catch (e) { toast(e.message, 'err'); }
    }));
}

/* ── 2a. hf tokens + datasources ────────────────────────────────────────── */

$('#hf-add-btn').addEventListener('click', () => $('#hf-add').classList.toggle('hidden'));
$('#ds-add-btn').addEventListener('click', () => $('#ds-add').classList.toggle('hidden'));

$('#hf-add').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target); const err = $('.err', e.target); err.textContent = '';
  try {
    await api('/api/hf-tokens', { method: 'POST',
      body: { label: f.get('label'), token: f.get('token').trim() } });
    e.target.reset(); e.target.classList.add('hidden');
    toast('đã thêm HF token', 'ok'); await refreshAll();
  } catch (ex) { err.textContent = ex.message; }
});

function renderHfTokens() {
  $('#hf-list').innerHTML = state.hfTokens.length ? state.hfTokens.map((t) => `
    <div class="card row">
      <div class="grow">
        <b>${esc(t.label)}</b>
        <div class="muted small mono">${esc(t.hf_user || '?')} · ${esc(t.token_masked)}</div>
      </div>
      <button class="danger tiny" data-del-hf="${t.id}">Xoá</button>
    </div>`).join('') : '<div class="card empty">Chưa có Hugging Face token</div>';
  $$('[data-del-hf]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Xoá token này?')) return;
    try { await api(`/api/hf-tokens/${b.dataset.delHf}`, { method: 'DELETE' });
      toast('đã xoá', 'ok'); await refreshAll(); } catch (e) { toast(e.message, 'err'); }
  }));
  const sel = $('#ds-add select[name=hf_token_id]');
  sel.innerHTML = state.hfTokens.map((t) =>
    `<option value="${t.id}">${esc(t.label)} (${esc(t.hf_user || '?')})</option>`).join('');
}

$('#ds-browse').addEventListener('click', (e) => guard(e.target, async () => {
  const form = $('#ds-add');
  const tid = form.hf_token_id.value;
  const repo = form.repo_id.value.trim();
  if (!tid || !repo) throw new Error('chọn token và nhập repo_id trước');
  const d = await api(`/api/hf-tokens/${tid}/files?repo_id=${encodeURIComponent(repo)}`
    + `&repo_type=${form.repo_type.value}`);
  $('#bin-options').innerHTML = d.bin.map((f) =>
    `<option value="${esc(f.path)}">${fmtBytes(f.size)}</option>`).join('');
  $('#idx-options').innerHTML = d.idx.map((f) =>
    `<option value="${esc(f.path)}">${fmtBytes(f.size)}</option>`).join('');
  if (d.bin[0] && !form.bin_path.value) form.bin_path.value = d.bin[0].path;
  if (d.idx[0] && !form.idx_path.value) form.idx_path.value = d.idx[0].path;
  toast(`tìm thấy ${d.bin.length} file .bin, ${d.idx.length} file .idx`, 'ok');
}));

$('#ds-add').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target); const err = $('.err', e.target); err.textContent = '';
  try {
    await api('/api/datasources', { method: 'POST', body: {
      label: f.get('label'), hf_token_id: +f.get('hf_token_id'),
      repo_id: f.get('repo_id').trim(), repo_type: f.get('repo_type'),
      bin_path: f.get('bin_path').trim(), idx_path: (f.get('idx_path') || '').trim() } });
    e.target.reset(); e.target.classList.add('hidden');
    toast('đã thêm dataset', 'ok'); await refreshAll();
  } catch (ex) { err.textContent = ex.message; }
});

/* Hugging Face web links. Everything a run touches lives on the Hub — the .bin it reads
   and the relay repo its checkpoints go to — but the ids were only ever visible inside a
   form or buried in a job card, so "which repo is this actually using, and is anything in
   it" meant going and looking. */
const hfRepoUrl = (repo, kind) =>
  `https://huggingface.co/${kind === 'dataset' ? 'datasets/' : ''}${repo}`;
const hfFileUrl = (repo, kind, path) => `${hfRepoUrl(repo, kind)}/blob/main/${path}`;

function renderDatasources() {
  $('#ds-list').innerHTML = state.datasources.length ? state.datasources.map((d) => `
    <div class="card row">
      <div class="grow">
        <b>${esc(d.label)}</b>
        <div class="small mono">
          <a href="${hfRepoUrl(d.repo_id, d.repo_type)}" target="_blank" rel="noopener"
            >${esc(d.repo_id)}</a>
          <span class="muted">· ${esc(d.bin_path)}${d.idx_path ? ` + ${esc(d.idx_path)}` : ''}</span>
        </div>
      </div>
      <button class="danger tiny" data-del-ds-row="${d.id}">Xoá</button>
    </div>`).join('') : '<div class="card empty">Chưa có dataset nào</div>';
  $$('[data-del-ds-row]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Xoá dataset này khỏi danh sách?')) return;
    try { await api(`/api/datasources/${b.dataset.delDsRow}`, { method: 'DELETE' });
      toast('đã xoá', 'ok'); await refreshAll(); } catch (e) { toast(e.message, 'err'); }
  }));
  renderHfRepos();
}

/* Every Hugging Face repo this install uses, in one list: the datasets on the way in and
   each job's relay repo on the way out, with the files worth opening. The relay files are
   named rather than listed from the Hub — asking would cost one API call per job on every
   poll, and these four are the only things the kernel ever pushes. */
function renderHfRepos() {
  const wrap = $('#hf-repos');
  if (!wrap) return;
  const rows = [
    ...state.datasources.map((d) => ({
      dir: 'vào', kind: d.repo_type || 'dataset', repo: d.repo_id, label: d.label,
      files: [d.bin_path, d.idx_path].filter(Boolean),
    })),
    ...state.jobs.map((j) => ({
      dir: 'ra', kind: 'model', repo: j.ckpt_repo, label: j.name,
      files: ['ckpt_latest.pt', 'progress.json', 'session_tail.log', 'train_log.csv'],
    })),
  ].filter((r) => r.repo);

  wrap.innerHTML = rows.length ? rows.map((r) => `
    <div class="card row">
      <span class="pill ${r.dir === 'ra' ? 'ok' : ''}">${r.dir}</span>
      <div class="grow">
        <b>${esc(r.label)}</b>
        <div class="small mono">
          <a href="${hfRepoUrl(r.repo, r.kind)}" target="_blank" rel="noopener"
            >${esc(r.repo)}</a> <span class="muted">· ${esc(r.kind)}</span>
        </div>
        <div class="small mono muted">${r.files.map((f) =>
          `<a href="${hfFileUrl(r.repo, r.kind, f)}" target="_blank" rel="noopener"
            >${esc(f)}</a>`).join(' · ')}</div>
      </div>
      <button class="ghost tiny" data-copy-repo="${esc(hfRepoUrl(r.repo, r.kind))}">Copy link</button>
    </div>`).join('') : '<div class="card empty">Chưa có repo nào</div>';

  $$('[data-copy-repo]').forEach((b) => b.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(b.dataset.copyRepo);
      toast('đã copy link', 'ok');
    } catch { toast(b.dataset.copyRepo, 'err'); }   // no clipboard: show it to select by hand
  }));
}

/* ── 2b. script editor ──────────────────────────────────────────────────── */

function renderScriptPicker() {
  const sel = $('#script-picker');
  const prev = sel.value;
  sel.innerHTML = state.scripts.map((s) =>
    `<option value="${s.id}">${esc(s.trainer)} — ${esc(s.name)}${s.is_seed ? ' [gốc]' : ''}</option>`
  ).join('');
  if (prev && state.scripts.some((s) => String(s.id) === prev)) sel.value = prev;
  if (sel.value) loadScript(+sel.value);
}

$('#script-picker').addEventListener('change', (e) => loadScript(+e.target.value));

async function loadScript(id) {
  try {
    const s = await api(`/api/scripts/${id}`);
    state.currentScript = s;
    $('#script-editor').value = s.source;
    $('#script-editor').readOnly = !!s.is_seed;
    $('#script-save').disabled = !!s.is_seed;
    $('#script-meta').textContent =
      `${s.trainer} · ${s.source.split('\n').length} dòng · cập nhật ${fmtTime(s.updated_at)}`
      + (s.is_seed ? ' · bản gốc chỉ đọc, hãy tạo bản sao để sửa' : '');
    $('#script-msg').textContent = '';
  } catch (e) { toast(e.message, 'err'); }
}

$('#script-fork').addEventListener('click', (e) => guard(e.target, async () => {
  const s = state.currentScript;
  if (!s) return;
  const name = prompt('Tên bản sao:', `${s.name} (sửa)`);
  if (!name) return;
  const created = await api('/api/scripts', { method: 'POST',
    body: { trainer: s.trainer, name, source: $('#script-editor').value } });
  state.scripts = await api('/api/scripts');
  renderScriptPicker();
  $('#script-picker').value = created.id;
  loadScript(created.id);
  renderJobForm();
  toast('đã tạo bản sao', 'ok');
}));

$('#script-save').addEventListener('click', (e) => guard(e.target, async () => {
  const s = state.currentScript;
  if (!s || s.is_seed) return;
  await api(`/api/scripts/${s.id}`, { method: 'PUT',
    body: { source: $('#script-editor').value } });
  state.scripts = await api('/api/scripts');
  $('#script-msg').textContent = 'đã lưu ✓ (cú pháp và khối CFG hợp lệ)';
  toast('đã lưu script', 'ok');
  renderJobForm();
}));

$('#script-preview').addEventListener('click', (e) => guard(e.target, async () => {
  const s = state.currentScript;
  if (!s) return;
  const txt = await api(`/api/scripts/${s.id}/preview`, { method: 'POST', body: {} });
  modal(`kernel sẽ push — ${s.name}`, txt);
}));

/* ── 2c. jobs ───────────────────────────────────────────────────────────── */

$('#job-add-btn').addEventListener('click', () => $('#job-add').classList.toggle('hidden'));

function renderJobForm() {
  const form = $('#job-add');
  form.trainer.innerHTML = state.trainers.map((t) =>
    `<option value="${t.key}">${esc(t.label)}</option>`).join('');
  form.hf_token_id.innerHTML = state.hfTokens.map((t) =>
    `<option value="${t.id}">${esc(t.label)}</option>`).join('');
  form.datasource_id.innerHTML = state.datasources.map((d) =>
    `<option value="${d.id}">${esc(d.label)} — ${esc(d.repo_id)}</option>`).join('');
  $('#job-accounts').innerHTML = state.accounts.map((a) => `
    <label><input type="checkbox" name="acct" value="${a.id}" ${a.enabled ? '' : 'disabled'}>
      ${esc(a.label)} <span class="muted small">
      ${a.gpu_free_hours === undefined ? '' : `${a.gpu_free_hours.toFixed(1)}h GPU`}</span></label>`).join('');
  syncScriptChoices();
}

function syncScriptChoices() {
  const form = $('#job-add');
  const t = form.trainer.value;
  form.script_id.innerHTML = state.scripts.filter((s) => s.trainer === t).map((s) =>
    `<option value="${s.id}">${esc(s.name)}${s.is_seed ? ' [gốc]' : ''}</option>`).join('');
}
$('#job-add').trainer.addEventListener('change', syncScriptChoices);

$('#job-add').addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target; const err = $('.err', form); err.textContent = '';
  let cfg;
  try { cfg = JSON.parse(form.cfg_overrides.value || '{}'); }
  catch { err.textContent = 'CFG overrides không phải JSON hợp lệ'; return; }
  const accts = $$('input[name=acct]:checked', form).map((c) => +c.value);
  try {
    await api('/api/jobs', { method: 'POST', body: {
      name: form.name.value, trainer: form.trainer.value,
      script_id: +form.script_id.value, datasource_id: +form.datasource_id.value,
      hf_token_id: +form.hf_token_id.value, ckpt_repo: form.ckpt_repo.value.trim(),
      account_ids: accts, max_sessions: +form.max_sessions.value || 0,
      cfg_overrides: cfg } });
    form.classList.add('hidden');
    toast('đã tạo job — bấm Bắt đầu để chạy', 'ok');
    await refreshJobs();
  } catch (ex) { err.textContent = ex.message; }
});

async function refreshJobs() {
  state.jobs = await api('/api/jobs');
  renderJobs();
  renderHfRepos();
}

/* The live log of a session that is still running. Kaggle refuses the log of a kernel
   that has not finished, so what is read here is the tail the kernel mirrors to its relay
   repo — the only way to see inside a session in flight. */
function liveSessionLog(id) {
  liveModal(`log trực tiếp — job ${id}`, async () => {
    const d = await api(`/api/jobs/${id}/session-log?refresh=1`);
    const p = d.progress || {};
    const head = [
      `session s${d.seq} · ${d.kernel_ref} · trạng thái Kaggle: ${d.status}`,
      `phase: ${p.phase ?? '—'}${p.note ? ` (${p.note})` : ''}`,
      `step ${p.step ?? '—'} · loss ${p.loss ?? '—'} · ${p.kt_s ?? '—'} kt/s · ` +
        `${p.tokens ? (p.tokens / 1e6).toFixed(1) + 'M tokens' : '— tokens'} · ` +
        `${p.session_min ? Number(p.session_min).toFixed(0) + ' phút' : '—'}`,
      `mirror checkpoint: ${p.ckpt_pushes ?? 0} lần · heartbeat: ${p.heartbeats ?? 0} lần`,
      p.errors && p.errors.length ? `lỗi kernel báo về: ${p.errors.join(' | ')}` : '',
      `đọc lúc ${fmtTime(d.fetched_at)} — ${d.hint}`,
      '─'.repeat(78), ''].filter(Boolean).join('\n');
    return head + (d.log || '(kernel chưa đẩy log nào lên repo relay)');
  });
}

function renderJobs() {
  const wrap = $('#jobs-list');
  if (!state.jobs.length) {
    wrap.innerHTML = '<div class="card empty">Chưa có job nào.</div>';
    return;
  }
  wrap.innerHTML = state.jobs.map((j) => {
    const s = j.current_session;
    const ck = j.checkpoint;
    let prog = {};
    try { prog = s && s.progress ? JSON.parse(s.progress) : {}; } catch { prog = {}; }
    const target = (j.cfg_overrides || {}).exit_tokens || 0;
    const pct = target && j.last_tokens ? (100 * j.last_tokens / target) : null;
    const accts = j.account_ids
      .map((id) => (state.accounts.find((a) => a.id === id) || {}).label || `#${id}`);
    return `
    <div class="job">
      <div class="job-head">
        <div class="grow">
          <div class="job-name">${esc(j.name)} <span class="muted small mono">${esc(j.trainer)}</span></div>
          <div class="muted small">
            ${j.total_sessions} session đã chạy${j.max_sessions ? ` / ${j.max_sessions}` : ''} ·
            ${accts.length} tài khoản: ${esc(accts.join(', '))}
          </div>
        </div>
        ${j.last_step ? `<span class="pill">step ${j.last_step.toLocaleString('vi-VN')}</span>` : ''}
        ${j.last_loss ? `<span class="pill">loss ${j.last_loss.toFixed(4)}</span>` : ''}
        ${j.last_tokens ? `<span class="pill">${(j.last_tokens / 1e6).toFixed(1)}M tok${
            pct !== null ? ` · ${pct.toFixed(2)}%` : ''}</span>` : ''}
        ${prog.phase ? `<span class="pill phase" title="${esc(prog.note || '')}">${esc(prog.phase)}</span>` : ''}
        ${statusPill(j.status)}
        ${j.status === 'running'
          ? `<button class="ghost tiny" data-pause="${j.id}">Tạm dừng</button>
             <button class="ghost tiny" data-tick="${j.id}">Kiểm tra ngay</button>`
          : `<button class="primary tiny" data-start="${j.id}">Bắt đầu</button>`}
        <button class="ghost tiny" data-detail="${j.id}">Chi tiết</button>
        <button class="danger tiny" data-del-job="${j.id}">Xoá</button>
      </div>
      <div class="job-body">
        <dl class="kv">
          <dt>Session hiện tại</dt><dd>${s
            ? `s${s.seq} · <a href="https://www.kaggle.com/code/${esc(s.kernel_ref)}"
                 target="_blank" rel="noopener">${esc(s.kernel_ref)}</a> ·
               ${esc(s.status)} · kiểm tra ${ago(s.last_poll)}`
            : '<span class="muted">chưa có</span>'}</dd>
          <dt>Script huấn luyện</dt><dd>${esc(j.trainer_label || j.trainer)}
            ${j.script_name
              ? `· <span class="mono">${esc(j.script_name)}</span>
                 <span class="muted small">${j.script_is_seed
                   ? '(bản gốc, đồng bộ từ engines/)' : '(bản sao đã sửa)'}</span>`
              : '<span class="muted">· script đã bị xoá</span>'}</dd>
          <dt>Repo relay checkpoint</dt><dd>${esc(j.ckpt_repo)}</dd>
          <dt>Checkpoint trên server</dt><dd>${ck
            ? `${fmtBytes(ck.size_bytes)} · step ${ck.step ?? '—'} · ${fmtTime(ck.created_at)}`
            : '<span class="muted">chưa tải về</span>'}
            <button class="ghost tiny" data-dl="${j.id}">Tải checkpoint mới nhất</button></dd>
          ${s ? `<dt>Log của session</dt><dd>
            <button class="ghost tiny" data-slog="${j.id}">Log trực tiếp (từ repo relay)</button>
            <button class="ghost tiny" data-klog="${j.id}">Log Kaggle (khi đã xong)</button>
            <span class="muted small">${prog.step
              ? `heartbeat gần nhất: step ${Number(prog.step).toLocaleString('vi-VN')} ·
                 ${esc(String(prog.kt_s ?? '—'))} kt/s · ${ago(prog.updated_at)}`
              : 'chưa có heartbeat nào'}</span></dd>` : ''}
          ${j.last_error ? `<dt>Ghi chú</dt><dd style="color:var(--warn)">${esc(j.last_error)}</dd>` : ''}
        </dl>
        <div class="log" data-joblog="${j.id}"></div>
      </div>
    </div>`;
  }).join('');

  state.jobs.forEach((j) => loadJobLog(j.id));

  $$('[data-start]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    await api(`/api/jobs/${b.dataset.start}/start`, { method: 'POST' });
    toast('job đã bắt đầu — session đầu tiên sẽ được push trong giây lát', 'ok');
    await refreshJobs();
  })));
  $$('[data-pause]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    await api(`/api/jobs/${b.dataset.pause}/pause`, { method: 'POST' });
    await refreshJobs();
  })));
  $$('[data-tick]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    await api(`/api/jobs/${b.dataset.tick}/tick`, { method: 'POST' });
    toast('đã kiểm tra', 'ok');
    await refreshJobs();
  })));
  $$('[data-dl]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    const ck = await api(`/api/jobs/${b.dataset.dl}/download-checkpoint`, { method: 'POST' });
    toast(`đã tải ${fmtBytes(ck.size_bytes)} về server`, 'ok');
    await refreshJobs();
  })));
  $$('[data-slog]').forEach((b) =>
    b.addEventListener('click', () => liveSessionLog(b.dataset.slog)));
  $$('[data-klog]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    const txt = await api(`/api/jobs/${b.dataset.klog}/kernel-log?tail=800`);
    modal(`log Kaggle — job ${b.dataset.klog}`, txt);
  })));
  $$('[data-detail]').forEach((b) => b.addEventListener('click', (e) => guard(e.target, async () => {
    const d = await api(`/api/jobs/${b.dataset.detail}`);
    modal(`job ${d.name}`, JSON.stringify(d, null, 2));
  })));
  $$('[data-del-job]').forEach((b) => b.addEventListener('click', async () => {
    if (!confirm('Xoá job này và checkpoint đã tải về?')) return;
    try { await api(`/api/jobs/${b.dataset.delJob}`, { method: 'DELETE' });
      toast('đã xoá', 'ok'); await refreshJobs(); } catch (e) { toast(e.message, 'err'); }
  }));
}

async function loadJobLog(id) {
  const el = $(`[data-joblog="${id}"]`);
  if (!el) return;
  try {
    const rows = await api(`/api/jobs/${id}/log?limit=40`);
    el.innerHTML = rows.length ? rows.map((r) =>
      `<div class="lvl-${esc(r.level)}"><time>${fmtTime(r.ts).slice(-8)}</time>
        <span>${esc(r.message)}</span></div>`).join('')
      : '<div class="empty">chưa có log</div>';
  } catch { /* the job may have just been deleted */ }
}

/* ── 3. inference ───────────────────────────────────────────────────────── */

async function refreshInfer() {
  const d = await api('/api/infer/state');
  $('#infer-ckpt').innerHTML = d.checkpoints.length ? d.checkpoints.map((c) =>
    `<option value="${c.id}">${esc(c.job_name || 'job ' + c.job_id)} — ${esc(c.trainer)} ·
      step ${c.step ?? '—'} · ${fmtBytes(c.size_bytes)}</option>`).join('')
    : '<option value="">chưa có checkpoint nào — chạy một job trước</option>';
  $('#prompt-picker').innerHTML = '<option value="">— chọn một prompt mẫu —</option>'
    + d.sample_prompts.map((p) => `<option>${esc(p)}</option>`).join('');
  renderModelInfo(d.loaded);
}

function renderModelInfo(m) {
  $('#infer-model').textContent = m
    ? `đã nạp: ${m.trainer} · L${m.n_layer}/D${m.n_embd} · vocab ${m.vocab_size.toLocaleString('vi-VN')}`
      + ` · ${(m.n_params / 1e6).toFixed(0)}M tham số · ${m.bitnet ? 'ternary' : 'fp32'}`
      + ` · ${fmtBytes(m.size_bytes)} · nạp mất ${m.load_sec}s · CPU`
    : 'chưa nạp model nào';
}

$('#prompt-picker').addEventListener('change', (e) => {
  if (e.target.value) $('#infer-prompt').value = e.target.value;
});

$('#infer-load').addEventListener('click', (e) => guard(e.target, async () => {
  const id = $('#infer-ckpt').value;
  if (!id) throw new Error('chưa có checkpoint để nạp');
  const bit = $('#infer-bitnet').value;
  const m = await api('/api/infer/load', { method: 'POST', body: {
    checkpoint_id: +id, bitnet: bit === '' ? undefined : bit === '1' } });
  renderModelInfo(m);
  toast(`đã nạp model trong ${m.load_sec}s`, 'ok');
}));

$('#infer-unload').addEventListener('click', (e) => guard(e.target, async () => {
  await api('/api/infer/unload', { method: 'POST' });
  renderModelInfo(null);
  $('#infer-stats').innerHTML = '';
  toast('đã giải phóng bộ nhớ', 'ok');
}));

function stats(items) {
  $('#infer-stats').innerHTML = items.map(([k, v, hi]) =>
    `<div class="stat"><div class="v ${hi ? 'hi' : ''}">${esc(v)}</div>
      <div class="k">${esc(k)}</div></div>`).join('');
}

$('#infer-run').addEventListener('click', (e) => guard(e.target, async () => {
  const prompt = $('#infer-prompt').value.trim();
  if (!prompt) throw new Error('nhập prompt trước');
  $('#infer-out').textContent = 'đang sinh…';
  const r = await api('/api/infer/run', { method: 'POST', body: {
    prompt, max_tokens: +$('#infer-max').value, temperature: +$('#infer-temp').value,
    top_p: +$('#infer-topp').value, raw: $('#infer-raw').checked } });
  $('#infer-out').textContent = r.completion || '(model không sinh ra token nào)';
  stats([
    ['token/giây (decode)', r.decode_tok_s ?? '—', true],
    ['token/giây (prefill)', r.prefill_tok_s ?? '—'],
    ['token sinh ra', r.generated_tokens],
    ['token prompt', r.prompt_tokens],
    ['thời gian decode', `${r.decode_sec}s`],
    ['thời gian prefill', `${r.prefill_sec}s`],
  ]);
}));

$('#infer-bench').addEventListener('click', (e) => guard(e.target, async () => {
  $('#infer-out').textContent = 'đang chạy benchmark…';
  const r = await api('/api/infer/bench', { method: 'POST', body: { max_tokens: 64 } });
  $('#infer-out').textContent = r.runs.map((x) =>
    `▸ ${x.prompt}\n  ${x.completion.trim()}\n  ${x.generated_tokens} token, `
    + `${x.decode_tok_s} tok/s\n`).join('\n');
  stats([
    ['token/giây trung bình', r.avg_decode_tok_s ?? '—', true],
    ['tổng token sinh', r.total_generated],
    ['tổng thời gian', `${r.total_decode_sec}s`],
    ['số prompt', r.runs.length],
  ]);
}));

/* ── go ─────────────────────────────────────────────────────────────────── */
boot().catch(() => showLogin());
