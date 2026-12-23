# Matching lunar images when the Sun has moved

A lander can find its position by matching its camera image with an orbital map. On the Moon almost all contrast is shading, so a map taken under another Sun looks different. This project compares six matching methods on simulated terrain and measures how far the Sun may move before each one fails.

![The Sun moves around the site](figures/sun.gif)

The Sun moves around one site. Circles are templates that agree on the right position.

![Example](figures/example.png)

## Results

Share of images matched to within 4 m, 30 sites each, Sun elevation 20 degrees:

| change of azimuth | 0-30° | 60° | 90° | 120° | 150-180° | 90°, rough terrain |
|---|---:|---:|---:|---:|---:|---:|
| SIFT | 100 % | 0 | 0 | 0 | 0 | 0 |
| ORB | 100 % | 3 | 0 | 0 | 0 | 0 |
| grey-level correlation | 100 % | 50 | 0 | 0 | 0 | 0 |
| oriented gradients, sign ignored | 100 % | 90 | 0 | 17 | 100 | 0 |
| learned descriptor | 100 % | 100 | 100 | 100 | 100 | 13 |
| **map relit from an elevation model** | 100 % | 100 | 100 | 100 | 100 | **97** |

![Results](figures/results.png)

- With the Sun on the opposite side the same edges appear with reversed sign, and a descriptor that ignores the sign still works. At 90 degrees other slopes are lit and the old edges are gone.
- The learned descriptor needs no elevation model but fails on terrain rougher than its training set.
- Relighting works with an elevation model of 8 m for a map of 2 m per pixel. With 16 m it matches 87 %, with 32 m nothing.

## Why 90 degrees is the hard case

With the Sun on the other side a crater looks like its own negative: grey values correlate at -0.86, but the edges run in the same directions. At 90 degrees other edges appear, and only the learned descriptor still recognises the place.

![Edges under three Suns](figures/edges.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the renderer
cd src
python evaluate.py   # uses the trained descriptor in results/; about 25 min on one core
python figures.py
python explain.py    # edges.png
python animate.py    # sun.gif; needs ffmpeg
python train.py      # only to train the descriptor again; about 30 min
```

| file | purpose |
|---|---|
| `src/data.py` | orbital maps, descent images, navigation errors |
| `src/matchers.py` | keypoints, template grid, oriented gradients, descriptor network |
| `src/train.py` | trains the descriptor on 36 sites under 7 Suns each |
| `src/evaluate.py` | azimuth, elevation, other terrain, quality of the elevation model |

## Limits

The terrain is synthetic. Scale and rotation are nearly known from the navigation state, so this is no solution for a lost lander.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
