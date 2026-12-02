"""Mix the spoken line into the procedural score, ducking the music under it."""
import sys, wave
import numpy as np
import render2

SCORE = 'work/score2.wav'
LINE = 'work/line.wav'
OUT = 'work/score_voice.wav'
T0 = 16.4          # the line lands as the vision is fully present


def read(path):
    w = wave.open(path, 'rb')
    n, sr, ch = w.getnframes(), w.getframerate(), w.getnchannels()
    d = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    d = d.reshape(-1, ch)
    if ch == 1:
        d = np.repeat(d, 2, axis=1)
    return d, sr


def main():
    render2.write_audio(SCORE)
    sc, sr = read(SCORE)
    ln, lsr = read(LINE)
    assert lsr == sr
    # trim the leading silence
    env = np.abs(ln).max(1)
    idx = np.where(env > env.max() * 0.04)[0]
    ln = ln[max(0, idx[0] - int(0.04 * sr)): idx[-1] + int(0.25 * sr)]
    ln = ln / max(1e-6, np.abs(ln).max()) * 0.62
    i0 = int(T0 * sr)
    dur = len(ln)
    out = sc.copy()
    # duck the music under the voice
    a = int((T0 - 0.5) * sr)
    b = int((T0 + dur / sr + 0.8) * sr)
    b = min(b, len(out))
    g = np.ones(len(out), np.float32)
    ramp = np.linspace(1.0, 0.42, 25)
    g[a:a + 25] = ramp
    g[a + 25:b - 25] = 0.42
    g[b - 25:b] = np.linspace(0.42, 1.0, 25)
    out *= g[:, None]
    out[i0:i0 + dur] += ln[: len(out) - i0]
    peak = float(np.abs(out).max())
    if peak > 0.97:
        out *= 0.97 / peak
    pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
    with wave.open(OUT, 'wb') as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())
    print('line at', T0, 's, len', round(dur / sr, 2), 'peak', round(float(np.abs(out).max()), 3))


if __name__ == '__main__':
    main()
