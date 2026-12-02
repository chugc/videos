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

## Cosmic Transformation II — 60 s (river portrait)

Deliverable: **`cosmic_transformation_60s.mp4`** (H.264, 1080x1920, 30 fps, 60.0 s, with score).

Built from `assets/hero2.jpg` (the river portrait). Same procedural approach, but the
subject is composited to *sit inside* the scene rather than on top of it:

* soft-edged matte (`segment6.py`, Chaikin-smoothed trace + 2.6 px feather)
* multiplicative light wrap + highlight rolloff (his pale shirt never clips)
* ambient occlusion — he blocks the cosmic light behind him
* colour-matched rim light that is noise-modulated and direction-aware
* a thin cosmic haze passes over the whole frame, plus foreground bokeh
* light *through* him: his shadow side is mixed with the cosmos behind him, and a
  veil of air passes in front, so he sits inside the nebula instead of on top
* his edges get the same optical softness as the cosmos (1.4 px boundary defocus)
* the dissolve boundary is a gnawed, particle-rich burn rather than a cut line
* his lower body is out of frame, so the "cut" never reads as a scissor edge;
  the river of stars grows from the bottom of frame to take over

Beat sheet (60 s)
| time | beat |
|------|------|
| 0-3 s | the river, real and still; slow push in; first sparks |
| 3-11 s | a wavefront of stardust sweeps down, night falls into nebula |
| 11-20 s | energy ribbons spiral around him, orbiting motes, rim light |
| 20-30 s | the river turns to a flow of stars; he begins to rise |
| 30-42 s | the galaxy portal opens; stardust streams into his body |
| 42-46 s | shockwave burst, camera kick, his lower body starts to go |
| 46-54 s | he turns into a being of light, galaxies swirl, light rays |
| 54-60 s | peak radiance, then full-frame nebula finale |

Renderer: `render2.py` (timeline-driven, `--part i --nparts n` renders segments in
parallel; `--preview` writes a contact sheet for `--times a,b,c`).

```bash
.venv/bin/python segment6.py
.venv/bin/python render2.py --res 1920 --part 0 --nparts 2 --out work/seg0.mp4
.venv/bin/python render2.py --res 1920 --part 1 --nparts 2 --out work/seg1.mp4
# concat + score
ffmpeg -f concat -safe 0 -i segs.txt -c copy work/video.mp4
ffmpeg -i work/video.mp4 -i work/score2.wav -c:v copy -c:a aac -b:a 192k -shortest out.mp4
```

## Cosmic Transformation III — 60 s, with the vision and a spoken line

Deliverable: **`cosmic_transformation_60s_two.mp4`** (H.264, 1080x1920, 30 fps, 60.0 s).

Same river portrait as II, plus a second subject: at ~13 s a luminous *vision* of
her appears in the nebula above him (soft oval of light, feathered by a radial
falloff, bright indoor background suppressed — no cut-out edge anywhere), prays,
and dissolves into stardust at ~33 s. He speaks one line at 16.4 s:

> বড়দের সম্মান করো।

`girlmatte.py` builds the feathered oval (`assets/girl_a.png`), `render2.vision()`
composites it (violet grade, rim, bloom, starburst, rising column of light, motes),
and `mix_voice.py` mixes the synthesised line into the procedural score with a
music duck. The camera push-in was reduced and the final flash softened so the
transformation itself stays readable.

```bash
.venv/bin/python girlmatte.py
.venv/bin/python mix_voice.py
.venv/bin/python render2.py --res 1920 --part 0 --nparts 2 --out work/segA.mp4
.venv/bin/python render2.py --res 1920 --part 1 --nparts 2 --out work/segB.mp4
# concat -> work/vidC.mp4, then mux work/score_voice.wav
```
