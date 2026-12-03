"""How many credits a finished video really costs — per tool, per clip, per day.

    python credit_calc.py            # 60 s film, 8 s clips, 3 takes per keeper
    python credit_calc.py --seconds 30 --clip 8 --keeper 3
"""
import argparse

# credits per second of *generated* video (free-tier friendly settings)
# daily = free credits that come back every day, once = one-time free grant
TOOLS = [
    # name, credits/second, free daily, free once, notes
    ("Google Flow — Veo 3.1 Lite 720p", 10 / 8, 50, 0, "10 credits per clip, any of 4/6/8 s"),
    ("Google Flow — Omni Flash 1.2 720p", 12 / 8, 50, 0, "12 credits per 8 s; 4 at 360p/4 s"),
    ("Dreamina — Seedance 2.0 Mini 720p", 5, 120, 0, "5 credits/s; 120/day is the US figure"),
    ("Dreamina — Seedance 2.0 Fast 720p", 8, 120, 0, "8 credits/s"),
    ("Dreamina — Seedance 2.0 Pro 720p", 17, 120, 0, "17 credits/s"),
    ("Kling 3.0 720p, no audio", 6, 0, 66, "30 credits per 5 s; 66 free credits a month"),
    ("Kling 3.0 1080p, no audio", 8, 0, 66, "40 credits per 5 s"),
    ("Hailuo H3 768p", 7, 0, 150, "7 credits/s; one-time pack, dies in 3 days"),
    ("PixVerse V6 540p, no audio", 7, 30, 60, "35 credits per 5 s"),
    ("PixVerse V6 360p, with audio", 5, 30, 60, "25 credits per 5 s"),
    ("Runway Gen-4 Turbo", 5, 0, 125, "25 credits per 5 s; 125 once, never refills"),
    ("Runway Gen-4.5", 12, 0, 125, "12 credits/s"),
    ("Wan 2.2 (self-host / free Space)", 0, 0, 0, "unlimited, no watermark — you wait instead of paying"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--clip', type=float, default=8, help='seconds per generated clip')
    ap.add_argument('--keeper', type=float, default=3, help='takes needed per usable clip')
    a = ap.parse_args()

    clips = a.seconds / a.clip
    gens = clips * a.keeper
    video_s = gens * a.clip
    print(f'{a.seconds:.0f} s film  =  {clips:.0f} clips x {a.clip:.0f} s'
          f'  ->  {gens:.0f} generations ({video_s:.0f} s of generated video)')
    print(f'{"tool":38s} {"per clip":>9s} {"total":>8s} {"free/day":>9s} {"days":>7s}')
    print('-' * 78)
    for name, cps, daily, once, note in TOOLS:
        per_clip = cps * a.clip
        total = cps * video_s
        if cps == 0:
            days = '0 (queue)'
        elif daily:
            days = f'{total / daily:.1f}'
        elif once:
            cap = once / per_clip if per_clip else 0
            days = f'only {cap:.1f} clips'
        else:
            days = '—'
        print(f'{name:38s} {per_clip:9.0f} {total:8.0f} {daily or once:9.0f} {days:>7s}')
    print('\n"days" = how long the free allowance takes to cover the whole film.')


if __name__ == '__main__':
    main()
