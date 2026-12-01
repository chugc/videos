# videos

AI-assisted video work. The current piece is a 10-second vertical (9:16) cosmic
transformation built from a single portrait photo.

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
