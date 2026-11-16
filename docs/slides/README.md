# Final presentation (#28)

`LayerPager.pptx`: 9 slides for a 10-minute talk on the NC State 16:9 template
(`ncstate-template.potx`, from the course).

The speaker notes are the full script, word for word, split evenly: Taylor
gives slides 1-4 and 9 (the problem and the design, then the wrap-up), and Ayden
gives slides 5-8 (method, results, the gap, the demo). Each note starts with the
speaker and an estimated time at 125 words a minute. That comes to about 4
minutes each, which leaves time for transitions and a question or two. Print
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

```bash
scripts/bench/demo.sh -l 50 -n 16
```

It runs the same llama.cpp command under a 50% cap, first on plain mmap and
then on LayerPager, each from a cold cache, then prints a summary. It takes
about a minute, so the script narrates the recorded run on the slide and only
runs it live if there's time left. It needs the usual VM setup (`make`, the model, sudo for
dropping caches). The slide shows the output of a real run: plain mmap at 0.45
tokens/s and LayerPager at 1.80, both peaking under the cap, with the same
generated text.
