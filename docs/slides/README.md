# Final presentation (#28)

`LayerPager.pptx`: 9 slides for a 10-minute talk on the NC State 16:9 template
(`ncstate-template.potx`, from the course).

The speaker notes are the full script, word for word, split evenly: Taylor
gives slides 1-4 and 9 (the problem and the design, then the wrap-up), and Ayden
gives slides 5-8 (method, results, the gap, the demo). Each note starts with the
speaker and an estimated time at 125 words a minute. That comes to about 4:10
each, which leaves time for transitions and a question or two. Print
them from PowerPoint with File > Print > Notes Pages.

## Rebuild

`build_deck.py` builds the deck from the template and the committed results.
The charts are native PowerPoint charts filled from `results/summary.csv`,
`results/shared_summary.csv` and `results/threads_ab_50.csv`, so edit numbers
there, not in the deck.

```bash
pip install python-pptx            # in a venv on Ubuntu 24.04
python3 docs/slides/build_deck.py  # writes docs/slides/LayerPager.pptx
```

Small wording or layout changes can also be made directly in PowerPoint; the
charts and diagrams are editable shapes.

## Demo (slide 8)

Slide 8 plays `demo-50pct.mp4`, a real-time recording (70 s) of

```bash
scripts/bench/demo.sh -l 50 -n 16
```

That script runs the same llama.cpp command under a 50% cap, first on plain
mmap and then on LayerPager, each from a cold cache, and prints a summary. The
host was noisy, so we recorded three takes:

- LayerPager: 1.01, 1.25 and 1.08 tok/s
- plain mmap: 0.44, 0.39 and 0.41 tok/s

The video is the middle take: 0.41 against 1.08 tok/s, about 2.6x, with the
same text and a peak of 905 MiB. Over the full 10-run matrix the gap at 50% is
3.0x. The slide text and Ayden's script take their numbers from that take's
recording, `results/demo_50pct.cast`.

`scripts/bench/record_demo.py` made the video. It runs the command in a
pseudo-terminal, saves the output with its timing, and replays that into
1280x720 frames. Rendering the committed recording again gives the same file:

```bash
pip install pyte imageio-ffmpeg pillow
scripts/bench/record_demo.py render results/demo_50pct.cast docs/slides/demo-50pct.mp4
```

To run the demo live instead (about a minute), use the command above after the
usual VM setup.
