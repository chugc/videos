# videos

AI-assisted video work. Two things live here:

1. **Prompt Video Generator** — a perchance.org-style web app: type a prompt,
   pick a style, get a generated MP4 (with synthesised soundtrack).
2. **Cosmic Transformation** — a 10-second vertical (9:16) cinematic piece
   built from a single portrait photo.

## Prompt Video Generator (web app)

```
index-of-the-app:  server.py + videogen.py + web/
```

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python server.py                 # -> http://localhost:3000
```

Type a prompt (`neon city rain at midnight`, `golden desert sunset`, ...), pick
one of 12 styles, aspect ratio / duration / resolution / seed, hit generate.
Everything is **procedural** — seeded noise fields, particle systems, typography
and light rendered frame-by-frame into ffmpeg (same pipeline as `render.py`) —
so the same prompt + seed always yields the same video. Theme (palette) is
auto-detected from prompt keywords, or pick one manually.

| | |
|---|---|
| styles | particles, nebula, waves, starfield, matrix, glitch, typewriter, fireworks, synthwave, plasma, rings, kaleido |
| themes | auto, cosmic, fire, ocean, neon, sunset, forest, mono, gold, candy |
| output | H.264 MP4 + AAC soundtrack, 16:9 / 9:16 / 1:1, 480p–1080p, 3–15 s |

CLI works too:

```bash
.venv/bin/python videogen.py --list
.venv/bin/python videogen.py --prompt "cosmic ocean waves" --style nebula --preview   # contact sheet
.venv/bin/python videogen.py --prompt "cosmic ocean waves" --style nebula --out work/clip.mp4
```

`server.py` exposes a small JSON API (`/api/generate`, `/api/status/<id>`,
`/api/video/<id>`, `/api/thumb/<id>`) — jobs render in a background worker, the
UI polls progress. Generated clips land in `work/generated/` (gitignored).

## Cosmic Transformation (10s, 1080x1920)

Deliverable: **`cosmic_transformation_10s.mp4`** (H.264, 1080x1920, 30 fps, 10.0 s, with score).

Beat sheet
| time | beat |
|------|------|
| 0-2s | the man stands still in the tea garden, glowing motes and stars appear, the real world starts to burn away into a nebula |
| 2-4s | blue / violet / pink energy spirals orbit him, rim light builds, a cosmic wind moves his clothes |
| 4-6s | he rises off the ground, streams of stardust flow into his body, his hands ignite, a galaxy portal opens behind him |
| 6-8s | a stardust shockwave bursts outward, his lower body disintegrates into rising particles and light |
| 8-10s | he becomes a radiant cosmic being while the portal, swirling galaxies and light rays peak, closing on a full-frame nebula |

### Pipeline

Everything is generated procedurally from the source photo — no frame-by-frame
diffusion — so the face, hair and clothing stay exactly on-model.

```
assets/hero.jpg          source portrait (uploaded)
assets/matte.png         hand-guided silhouette matte (segment5.py)
assets/nebula_plate.png  AI-generated nebula backdrop
assets/portal_ring.png   AI-generated galaxy portal
segment5.py              builds the matte: traced silhouette + GrabCut + colour evidence
render.py                the renderer: nebula/portal plates, particle systems,
                         levitation, dissolve, bloom, grade, camera -> ffmpeg pipe
```

### Rebuild

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python segment5.py                      # regenerate the matte
.venv/bin/python render.py --preview --res 1280   # contact sheet -> work/preview_sheet.jpg
.venv/bin/python render.py --res 1920 --out cosmic_transformation_10s.mp4
```

The soundtrack (`write_audio()` in `render.py`) is synthesised: sub drone, pad,
riser, impact and glass bells, muxed with ffmpeg.
