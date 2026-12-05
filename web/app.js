/* prompt video generator — UI logic */
const $ = (id) => document.getElementById(id);

const state = {
  style: 'particles', theme: 'auto', aspect: '16:9', res: 'hd',
  poll: null, job: null,
};

function chipGroup(container, items, current, onPick) {
  container.innerHTML = '';
  for (const [key, label] of items) {
    const b = document.createElement('button');
    b.className = 'chip' + (key === current ? ' on' : '');
    b.textContent = label;
    b.onclick = () => {
      container.querySelectorAll('.chip').forEach((c) => c.classList.remove('on'));
      b.classList.add('on');
      onPick(key);
    };
    container.appendChild(b);
  }
}

async function init() {
  const meta = await (await fetch('/api/meta')).json();
  chipGroup($('styles'), Object.entries(meta.styles), state.style, (k) => (state.style = k));
  chipGroup($('themes'), meta.themes.map((t) => [t, t]), state.theme, (k) => (state.theme = k));
  chipGroup($('aspects'), meta.aspects.map((t) => [t, t]), state.aspect, (k) => (state.aspect = k));
  chipGroup($('res'), [['draft', 'fast 480p'], ['hd', 'hd 720p'], ['full', 'full 1080p']],
    state.res, (k) => (state.res = k));

  $('dur').oninput = (e) => ($('durval').textContent = e.target.value);
  $('dice').onclick = () => ($('seed').value = Math.floor(Math.random() * 65536));
  $('go').onclick = generate;
  $('prompt').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) generate();
  });

  loadGallery();
}

function showError(msg) {
  const el = $('error');
  el.textContent = msg;
  el.classList.remove('hidden');
}

function updateStatus(job) {
  const pct = Math.round((job.progress || 0) * 100);
  $('fill').style.width = pct + '%';
  const label = {
    queued: 'queued — render start hobe ekhn...',
    rendering: `rendering frames... ${pct}%`,
    done: 'done! ✨',
    error: 'failed',
  }[job.status] || job.status;
  $('status').textContent = label;

  if (job.status === 'done') {
    clearInterval(state.poll);
    $('go').disabled = false;
    $('progress').classList.add('hidden');
    showResult(job);
    loadGallery();
  } else if (job.status === 'error') {
    clearInterval(state.poll);
    $('go').disabled = false;
    $('progress').classList.add('hidden');
    showError(job.error || 'render failed');
  }
}

function showResult(job) {
  $('result').classList.remove('hidden');
  const v = $('player');
  v.src = job.video_url;
  v.play().catch(() => {});
  $('download').href = job.video_url;
  $('meta').textContent =
    `${job.prompt} · ${job.style} · ${job.theme} · ${job.size ? job.size.join('×') : ''} · ${job.dur}s · seed ${job.seed ?? '?'}`;
  $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function generate() {
  $('error').classList.add('hidden');
  const body = {
    prompt: $('prompt').value,
    title: $('title').value,
    style: state.style,
    theme: state.theme,
    aspect: state.aspect,
    res: state.res,
    dur: +$('dur').value,
    soundtrack: $('audio').checked,
  };
  const seed = $('seed').value;
  if (seed !== '') body.seed = +seed;

  $('go').disabled = true;
  $('progress').classList.remove('hidden');
  $('fill').style.width = '2%';
  $('status').textContent = 'sending prompt...';

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.error || 'request failed');
    state.job = job;
    clearInterval(state.poll);
    state.poll = setInterval(async () => {
      const r = await fetch(`/api/status/${job.id}`);
      if (r.ok) updateStatus(await r.json());
    }, 900);
    updateStatus(job);
  } catch (e) {
    $('go').disabled = false;
    $('progress').classList.add('hidden');
    showError(e.message);
  }
}

async function loadGallery() {
  try {
    const { items } = await (await fetch('/api/list')).json();
    if (!items.length) return;
    $('gallery-sec').classList.remove('hidden');
    const g = $('gallery');
    g.innerHTML = '';
    for (const it of items) {
      const fig = document.createElement('figure');
      fig.innerHTML = `<img src="${it.thumb_url}" loading="lazy" alt=""><figcaption>${it.prompt}</figcaption>`;
      fig.onclick = () => showResult(it);
      g.appendChild(fig);
    }
  } catch { /* gallery is best-effort */ }
}

init();
