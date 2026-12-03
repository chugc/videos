# Image-to-video prompt pack — the living character

For AI video models (Kling, Veo, Runway Gen-4, Pika, Hailuo, "Happy Horse" etc.).
Feed the **photo as the start frame**, paste the prompt, keep the shot 5 s, 9:16,
and chain the shots in order. Everything below is written to make the person
**act and breathe like a living human** — not a photo that slides or zooms.

Golden rules
- One action per 5 s clip. Never two.
- Always name the camera move and the ambient motion (wind, water, cloth).
- Always repeat "same face, same hairstyle, same clothing" — models drift otherwise.
- No neon, no portal, no galaxy unless a shot explicitly asks for it.

---

## SHOT 1 — he is alive at the river (0–5 s)
> Cinematic vertical 9:16 shot of a young man standing ankle-deep in a shallow
> river, arms folded, wearing sunglasses and a light mint t-shirt. He is alive and
> breathing: his chest rises and falls, his weight shifts slightly from one foot to
> the other, the river current tugs at the water around his ankles, his t-shirt
> flutters in a soft breeze, a few strands of hair move. He slowly turns his head
> a few degrees and his jaw tightens as he looks toward the camera. Overcast
> daylight, soft blue-green mountain haze behind him, gentle ripples and moving
> water highlights. Natural skin texture, realistic fabric wrinkles, shallow depth
> of field, 35 mm lens, slow dolly-in of 10 cm. Ultra realistic, documentary
> cinematography, no visual effects.

## SHOT 2 — breath, wind, water (5–10 s)
> Same young man, same face, same sunglasses and mint t-shirt, still standing in the
> river, medium shot. He exhales visibly, blinks behind the sunglasses, and looks
> down at the water; the river keeps flowing, small waves break around his calves,
> sunlight glitters on the moving surface. Camera slowly orbits 15 degrees to the
> right, handheld with a very slight float. Keep his identity exactly the same.
> Photorealistic, natural light, no effects.

## SHOT 3 — he speaks the line (10–13 s, for lip-sync)
> Same young man, medium close-up, chest up, looking straight into the lens, calm
> and respectful expression. He speaks one short sentence to camera: his lips, jaw
> and eyebrows move naturally with the words, he pauses, then gives a small nod.
> Stable head, minimal camera movement, soft overcast light on his face, river
> bokeh behind. Photorealistic, 50 mm lens, no effects.

## SHOT 4 — the girl across the water (13–18 s)
> Same river setting at dusk. Across the water, a young woman in a black hijab
> stands still, facing the camera, hands raised in prayer at chest height. She is
> alive: her eyes move, she blinks, her hijab and sleeves stir in the breeze, her
> lips move in a quiet prayer. Soft blue hour light, mist over the water, the man's
> shoulder is blurred in the foreground left. Slow push-in. Photorealistic,
> cinematic, natural light only, no glow, no fantasy effect.

## SHOT 5 — he answers her (18–23 s)
> Same young man, same clothes, standing in the river, seen from behind three
> quarter; he turns his head toward her and takes one slow step forward, the water
> splashing softly around his ankle, his shirt lifting in the wind. Camera cranes up
> and back slightly. Dusk, blue light, mist. Photorealistic, natural, no effects.

## SHOT 6 — light rising from the water (23–28 s, the only "magic" shot)
> Wide vertical shot at dusk. The young man stands in the middle of the river; a
> warm column of light rises slowly from the water around his feet and climbs his
> body, catching the edges of his shirt and arms. His hair and clothes lift gently
> as if in an updraught, his head tilts up, the water surface glows faintly. Camera
> slowly pushes in and rises. Photorealistic light, volumetric haze over the water,
> restrained and elegant — not neon, not a portal, no galaxy.

## SHOT 7 — he lifts (28–33 s)
> Same young man, same clothes, rising 30 cm above the river surface, toes just
> leaving the water, the surface rippling in a ring below him. His arms stay folded,
> his shirt and hair lift in the updraught, his face calm. Camera slowly circles
> around him. Dusk blue and warm rim light, mist, stars just beginning to appear in
> the sky. Photorealistic, cinematic, elegant.

---

## The line (Bangla, male voice)

> **বড়দের সম্মান করো।** — "Respect your elders."

Timing: speak it in SHOT 3 (10–13 s). Generate the voice separately, then run the
clip through a lip-sync tool (Runway Act-One, Hedra, Sync.so, Kling lip-sync) and
paste the audio in. Keep the music 6 dB down under the line.

---

## Negative prompt (paste in every shot)

> cartoon, anime, illustration, 3d render, cgi, plastic skin, deformed face,
> different face, different person, extra people, extra fingers, warped hands,
> text, watermark, logo, subtitles, neon glow, glowing eyes, galaxy, nebula,
> portal, lens flare spam, over-saturated, oversharpened, jitter, flicker,
> morphing face, fast camera, zoom jump, TV, monitor, computer

---

## Continuity notes

- Use the **same start image** for every shot of the man; never let the model
  regenerate his face from text.
- If the model has a character/reference mode, upload the portrait there too.
- Keep dress identical: mint t-shirt with the small "going" print, dark shorts,
  black sunglasses.
- 24 fps for film feel, 30 fps if the tool defaults to it.
- Generate 3 takes per shot, keep the one where the face stays closest to the photo.
