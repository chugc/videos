#!/usr/bin/env python3
"""
Prompt Video Generator — web UI + JSON API (stdlib only).

    python server.py            # http://localhost:3000

Endpoints:
    GET  /                  web UI (web/index.html)
    GET  /static/<file>     css / js
    GET  /api/meta          styles, themes, option lists
    POST /api/generate      {prompt, style, theme, aspect, dur, res, seed, title, soundtrack}
    GET  /api/status/<id>   {status, progress, video_url, thumb_url, error}
    GET  /api/video/<id>    the MP4 (Range supported)
    GET  /api/thumb/<id>    poster JPEG
    GET  /api/list          recent finished clips
"""
import json
import os
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from videogen import (ASPECTS, FPS, RES_LONG_SIDE, STYLES, THEME_PALETTES, VideoGen,
                      encode)

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, 'web')
OUT = os.path.join(ROOT, 'work', 'generated')
os.makedirs(OUT, exist_ok=True)

PORT = int(os.environ.get('PORT', '3000'))
MAX_JOBS = 40
MAX_PROMPT = 160

jobs = {}
jobs_lock = threading.Lock()
q = queue.Queue()


# ----------------------------------------------------------------- jobs
def worker():
    while True:
        jid = q.get()
        with jobs_lock:
            job = jobs.get(jid)
        if not job:
            continue
        try:
            job['status'] = 'rendering'
            gen = VideoGen(prompt=job['prompt'], style=job['style'], theme=job['theme'],
                           aspect=job['aspect'], dur=job['dur'], res=job['res'],
                           seed=job['seed'], title=job['title'], soundtrack=job['soundtrack'])
            job['seed'] = gen.seed
            job['theme'] = gen.theme
            job['size'] = [gen.W, gen.H]

            def progress(v):
                job['progress'] = round(float(v), 3)

            encode(gen, job['video'], progress=progress,
                   thumb_path=job['thumb'], preset='faster', crf=19)
            job['status'] = 'done'
            job['progress'] = 1.0
        except Exception as e:  # noqa: BLE001 — surface any render failure to the UI
            job['status'] = 'error'
            job['error'] = str(e)[:400]
        finally:
            q.task_done()


threading.Thread(target=worker, daemon=True).start()


def prune_jobs():
    with jobs_lock:
        done = [j for j in jobs.values() if j['status'] in ('done', 'error')]
        while len(jobs) > MAX_JOBS and done:
            old = done.pop(0)
            for k in ('video', 'thumb'):
                try:
                    os.remove(old[k])
                except OSError:
                    pass
            jobs.pop(old['id'], None)


def job_view(job):
    v = {k: job[k] for k in ('id', 'status', 'progress', 'prompt', 'style', 'theme',
                             'aspect', 'dur', 'res', 'title', 'created') if k in job}
    if job['status'] == 'done':
        v['video_url'] = f"/api/video/{job['id']}"
        v['thumb_url'] = f"/api/thumb/{job['id']}"
        v['size'] = job.get('size')
    if job['status'] == 'error':
        v['error'] = job.get('error', 'render failed')
    return v


def parse_generate(body):
    style = body.get('style', 'particles')
    if style not in STYLES:
        raise ValueError(f'unknown style: {style}')
    theme = body.get('theme', 'auto')
    if theme not in ('auto', *THEME_PALETTES):
        theme = 'auto'
    aspect = body.get('aspect', '16:9')
    if aspect not in ASPECTS:
        raise ValueError(f'unknown aspect: {aspect}')
    res = body.get('res', 'hd')
    if res not in RES_LONG_SIDE:
        raise ValueError(f'unknown res: {res}')
    dur = float(body.get('dur', 8))
    if not 2 <= dur <= 15:
        raise ValueError('dur must be 2..15 seconds')
    prompt = str(body.get('prompt', ''))[:MAX_PROMPT].strip() or 'dream beyond the stars'
    title = str(body.get('title', ''))[:80].strip()
    seed = body.get('seed', None)
    if seed is not None:
        seed = int(seed) & 0xFFFF
    return dict(prompt=prompt, style=style, theme=theme, aspect=aspect, dur=dur,
                res=res, seed=seed, title=title, soundtrack=bool(body.get('soundtrack', True)))


# ----------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    # ---- helpers
    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, ctype, download_name=None):
        if not os.path.isfile(path):
            self.send_json({'error': 'not found'}, 404)
            return
        size = os.path.getsize(path)
        start, end = 0, size - 1
        code = 200
        rng = self.headers.get('Range')
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
                if start <= end:
                    code = 206
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        if download_name:
            self.send_header('Content-Disposition', f'attachment; filename="{download_name}"')
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(65536, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    # ---- routes
    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path in ('/', '/index.html'):
            self.send_file(os.path.join(WEB, 'index.html'), 'text/html; charset=utf-8')
        elif path.startswith('/static/'):
            name = os.path.basename(path)
            ext = os.path.splitext(name)[1]
            ctype = {'.css': 'text/css', '.js': 'text/javascript'}.get(ext, 'application/octet-stream')
            self.send_file(os.path.join(WEB, name), ctype)
        elif path == '/api/meta':
            self.send_json({
                'styles': STYLES,
                'themes': ['auto'] + list(THEME_PALETTES),
                'aspects': list(ASPECTS),
                'resolutions': list(RES_LONG_SIDE),
                'fps': FPS,
            })
        elif path == '/api/list':
            with jobs_lock:
                items = [job_view(j) for j in sorted(jobs.values(), key=lambda j: -j['created'])
                         if j['status'] == 'done']
            self.send_json({'items': items[:12]})
        elif path.startswith('/api/status/'):
            jid = os.path.basename(path)
            with jobs_lock:
                job = jobs.get(jid)
            if not job:
                self.send_json({'error': 'unknown job'}, 404)
            else:
                self.send_json(job_view(job))
        elif path.startswith('/api/video/'):
            jid = os.path.basename(path)
            with jobs_lock:
                job = jobs.get(jid)
            if not job:
                self.send_json({'error': 'unknown job'}, 404)
                return
            name = re.sub(r'[^a-z0-9]+', '-', (job['prompt'] or 'clip').lower()).strip('-')[:40] or 'clip'
            self.send_file(job['video'], 'video/mp4', download_name=f'{name}.mp4')
        elif path.startswith('/api/thumb/'):
            jid = os.path.basename(path)
            with jobs_lock:
                job = jobs.get(jid)
            if not job:
                self.send_json({'error': 'unknown job'}, 404)
                return
            self.send_file(job['thumb'], 'image/jpeg')
        else:
            self.send_json({'error': 'not found'}, 404)

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        if path != '/api/generate':
            self.send_json({'error': 'not found'}, 404)
            return
        try:
            n = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(n) or b'{}')
            cfg = parse_generate(body)
        except (ValueError, json.JSONDecodeError) as e:
            self.send_json({'error': str(e)}, 400)
            return

        jid = uuid.uuid4().hex[:12]
        job = {
            'id': jid, 'status': 'queued', 'progress': 0.0, 'created': time.time(),
            'video': os.path.join(OUT, f'{jid}.mp4'),
            'thumb': os.path.join(OUT, f'{jid}.jpg'),
            **cfg,
        }
        with jobs_lock:
            jobs[jid] = job
        prune_jobs()
        q.put(jid)
        self.send_json(job_view(job), 202)


def main():
    srv = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f'prompt video generator -> http://localhost:{PORT}')
    srv.serve_forever()


if __name__ == '__main__':
    main()
