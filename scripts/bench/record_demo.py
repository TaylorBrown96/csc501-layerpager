#!/usr/bin/env python3
"""Record a terminal command in real time and render it to an MP4 (the
slides' demo video).

  scripts/bench/record_demo.py record OUT.cast -- CMD ...
      run CMD in a pseudo-terminal and save its output with timing (asciicast v2)
  scripts/bench/record_demo.py render IN.cast OUT.mp4
      replay it into 1280x720 frames at 10 fps; also writes OUT-poster.png
      (the frame just after the command ends, used as the slide's still)

The video is the command's real output with its real timing. The only
additions are the typed command line at the start (exactly the command that
ran), a caption bar with a clock, and line wrapping at word boundaries.

Linux only (pty/termios, and the DejaVu fonts under /usr/share/fonts). Needs
pyte, imageio-ffmpeg (bundles ffmpeg) and Pillow; scripts/env/setup_docs.sh
installs them into .venv/.

The slides' video (docs/slides/demo-50pct.mp4) is results/demo_50pct.cast:
  scripts/bench/record_demo.py record results/demo_50pct.cast -- scripts/bench/demo.sh -l 50 -n 16
  scripts/bench/record_demo.py render results/demo_50pct.cast docs/slides/demo-50pct.mp4
"""
import codecs
import fcntl
import json
import os
import select
import struct
import subprocess
import sys
import termios
import textwrap
import time

COLS, ROWS = 92, 26     # terminal size the command sees while recording


def record(out, cmd, cwd):
    """Run cmd in a pseudo-terminal and write its output, timestamped, to `out`."""
    # Start with a fake prompt and the command "typed" one character at a time,
    # so the video shows what ran. The real output starts after `offset` s.
    events = []
    t = 0.0
    events.append([t, "o", "$ "])
    t += 0.8
    for ch in " ".join(cmd):
        t += 0.045
        events.append([round(t, 3), "o", ch])
    t += 0.6
    events.append([round(t, 3), "o", "\r\n"])
    offset = t

    # A pty makes the command line-buffer like it would in a real terminal, so
    # tokens appear as they're generated instead of all at the end.
    master, slave = os.openpty()
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
    env = dict(os.environ, TERM="xterm-256color", COLUMNS=str(COLS), LINES=str(ROWS))
    start = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=cwd, stdin=slave, stdout=slave, stderr=slave, env=env,
                            start_new_session=True)
    os.close(slave)
    dec = codecs.getincrementaldecoder("utf-8")("replace")   # output may split a UTF-8 character
    log = []
    while True:     # read until the command exits and its output is drained
        r, _, _ = select.select([master], [], [], 0.2)
        if r:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            text = dec.decode(data)
            if text:
                events.append([round(offset + time.monotonic() - start, 3), "o", text])
                log.append(text)
        elif proc.poll() is not None:
            break
    proc.wait()
    end = offset + time.monotonic() - start
    # asciicast v2: a JSON header line, then one JSON [time, "o", text] per line.
    with open(out, "w") as f:
        f.write(json.dumps({"version": 2, "width": COLS, "height": ROWS, "timestamp": int(time.time()),
                            "env": {"TERM": "xterm-256color"}, "duration": round(end, 3)}) + "\n")
        for e in events:
            f.write(json.dumps(e) + "\n")
    sys.stdout.write("".join(log))
    print(f"\n[recorded {end:.1f} s, exit {proc.returncode}, {len(events)} events -> {out}]")
    return proc.returncode


def render(cast, out, fps=10, hold=4.0, cols=80, rows=23):
    """Replay a recording into an MP4: a terminal emulator (pyte) is fed the
    events in time order, and each frame draws its screen with Pillow and
    pipes it to ffmpeg. `hold` keeps the last screen up for that many seconds."""
    import imageio_ffmpeg
    import pyte
    from PIL import Image, ImageDraw, ImageFont

    with open(cast) as f:
        header = json.loads(f.readline())
        events = [json.loads(l) for l in f if l.strip()]
    # The demo prints plain text (no cursor moves), so it can be replayed on a
    # narrower screen than it was recorded on, for bigger type.
    W, H = 1280, 720
    BG, FG, DIM, HI, OK = (30, 30, 30), (235, 235, 235), (170, 170, 170), (255, 138, 138), (150, 220, 150)
    RED = (204, 0, 0)
    bar_h = 64
    pad_x, pad_y = 34, 22
    mono = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    sans_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    # Largest mono size whose cols x rows grid fits the terminal area.
    size = 30
    while True:
        font = ImageFont.truetype(mono, size)
        cw = font.getlength("M")
        ch = int(size * 1.32)
        if cw * cols <= W - 2 * pad_x and ch * rows <= H - bar_h - 2 * pad_y:
            break
        size -= 1
    title_font = ImageFont.truetype(sans_b, 24)
    sub_font = ImageFont.truetype(sans, 18)
    clock_font = ImageFont.truetype(mono, 24)

    # Replay onto a wide screen, then wrap each line at word boundaries to
    # `cols` when drawing (no word split across rows).
    screen = pyte.Screen(240, 80)
    stream = pyte.Stream(screen)
    duration = header.get("duration", events[-1][0]) + hold
    n_frames = int(duration * fps) + 1

    # ffmpeg reads raw RGB frames on stdin and encodes H.264 that PowerPoint plays.
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-preset", "slow", "-crf", "20", "-tune", "stillimage",
                             "-movflags", "+faststart", out], stdin=subprocess.PIPE)

    def line_color(text):
        """Highlight demo.sh's headers (dim), LayerPager's result (red) and the match line (green)."""
        s = text.strip()
        if s.startswith("== "):
            return DIM
        if s.startswith("LayerPager") and "tok/s" in s:
            return HI
        if s.startswith("same generated text: yes"):
            return OK
        return FG

    i_ev = 0
    end_cmd = events[-1][0]
    for k in range(n_frames):
        t = k / fps
        # Feed every event up to this frame's time into the terminal emulator.
        while i_ev < len(events) and events[i_ev][0] <= t:
            stream.feed(events[i_ev][2])
            i_ev += 1
        # Caption bar with the title and a real-time clock.
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, bar_h], fill=RED)
        d.text((pad_x, 9), "LayerPager demo", font=title_font, fill=(255, 255, 255))
        d.text((pad_x, 37), "Same llama.cpp command, same 50% memory cap: plain mmap, then LayerPager (real time)",
               font=sub_font, fill=(255, 225, 225))
        clock = min(t, end_cmd)
        d.text((W - pad_x, bar_h // 2), f"{int(clock // 60)}:{int(clock % 60):02d}", font=clock_font,
               fill=(255, 255, 255), anchor="rm")
        # The terminal text, wrapped to `cols`, tracking where the cursor lands.
        y0 = bar_h + pad_y
        out_rows, cursor = [], (0, 0)
        for r, line in enumerate(screen.display[:screen.cursor.y + 1]):
            text = line.rstrip()
            segs = textwrap.wrap(text, width=cols) if text else [""]
            color = line_color(text)
            for seg in segs:
                out_rows.append((seg, color))
            if r == screen.cursor.y:
                trailing = 1 if (text and screen.cursor.x > len(text)) else 0
                cursor = (len(segs[-1]) + trailing, len(out_rows) - 1)
        skip = max(0, len(out_rows) - rows)          # scroll if it ever overflows
        for i, (seg, color) in enumerate(out_rows[skip:]):
            if seg:
                d.text((pad_x, y0 + i * ch), seg, font=font, fill=color)
        # cursor (blinks while the command runs)
        if t <= end_cmd + 0.5 and int(t * 2) % 2 == 0:
            cx, cy = cursor[0], cursor[1] - skip
            d.rectangle([pad_x + cx * cw, y0 + cy * ch + 2, pad_x + (cx + 1) * cw - 1, y0 + (cy + 1) * ch - 4],
                        fill=(200, 200, 200))
        proc.stdin.write(img.tobytes())
        # Save the frame one second after the command ends as the poster image.
        if k == int(min(end_cmd + 1.0, duration - 0.1) * fps):
            img.save(os.path.splitext(out)[0] + "-poster.png")
    proc.stdin.close()
    proc.wait()
    print(f"[rendered {n_frames} frames at {fps} fps ({duration:.1f} s), font {size}px -> {out}]")


if __name__ == "__main__":
    # record OUT.cast -- CMD ...   |   render IN.cast OUT.mp4   |   anything else: print usage
    if len(sys.argv) >= 5 and sys.argv[1] == "record" and sys.argv[3] == "--":
        sys.exit(record(sys.argv[2], sys.argv[4:], os.getcwd()))
    if len(sys.argv) == 4 and sys.argv[1] == "render":
        render(sys.argv[2], sys.argv[3])
        sys.exit(0)
    sys.exit(__doc__)
