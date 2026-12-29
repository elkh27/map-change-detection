# Map change detection

Find streets that an aerial photo and OpenStreetMap (OSM) disagree about, and rank them for a
human reviewer.

![Aerial photo and OSM streets](docs/overlay.png)

**Result:** on an area it had never seen, a U-Net found 92% of the new paved streets, and 88% of the
street length it suggested was correct. A baseline without deep learning found 88%, but only 46% of
its suggestions were correct.

## Business question

A missing street makes routing, pickup points and ETAs wrong. Checking a whole city by eye is slow.
Which places should a map editor look at first?

## Run it

```bash
docker compose up --build
```

Or without Docker:

```bash
uv sync
uv run mapchange --config configs/pilot.yaml
```

Train the baseline on the development area and score it on the pilot area:

```bash
uv run mapchange data --config configs/dev.yaml
uv run mapchange baseline
```

Train the U-Net (on a free Kaggle GPU: `notebooks/train_kaggle.ipynb`) and score it:

```bash
uv sync --extra deep
uv run mapchange train-data
uv run mapchange train
uv run mapchange unet --config configs/test_san_antonio.yaml
```

The first run downloads the data. Later runs use the files in `data/`. The picture is saved in
`outputs/`.

## Data

| Data | Detail | Licence |
|---|---|---|
| USDA NAIP aerial photo | 2024-08-21, 0.6 m per pixel, RGB + near infrared, from Microsoft Planetary Computer | Public domain; credit USDA |
| OpenStreetMap | Snapshots of 2022-06-11, 2024-08-21 and 2026-12-01, from the Overpass API | ODbL; credit "© OpenStreetMap contributors" |

Pilot area: about 7 km² in north-east Pflugerville, Texas. A whole neighbourhood was built here
between the 2022 and 2024 photos, so the area has real map changes, not only simulated ones. It is
never used to train or tune a reported model.

Development area: the west side of Pflugerville, more than 1 km away. The baseline is trained and
tuned here. The U-Net is only tuned here.

Training areas for the U-Net: six areas in towns around Austin, listed in `configs/train.yaml`. The
code refuses a training area that is closer than 1 km to the development or pilot area.

OSM snapshots are kept in `data/`, so every run uses the same map. Photos are downloaded.

## Method so far

1. Read only the needed window of the NAIP image, on its original pixel grid.
2. Get OSM streets as they were on three fixed dates.
3. Find streets added since the oldest date by distance (10 m), not by OSM id, because editors
   split and redraw streets.
4. Keep service roads and tracks apart. OSM often leaves them out on purpose, so they are not
   errors.
5. Baseline: classify each pixel with gradient boosting on hand-made features (colour, NDVI,
   texture, and how uniform the photo is along a 30 m line), then keep long thin shapes.
6. U-Net: a ResNet-34 encoder with ImageNet weights, four input bands and random 307 m crops. Streets
   that were mapped after the photo date are ignored in training, because the photo may show them.
7. Test: pretend that the map is still the 2022 one and check which newer streets are found. New
   streets are labelled by hand as paved, under construction or not visible in the photo.

## Results

The test pretends that the map is still the 2022 one. Both methods use the same scoring code and the
same area, which was not used to train or tune them. The U-Net target and its threshold were
committed before the test, and the test was run once.

| New streets, pilot area | Baseline | U-Net | Target |
|---|---|---|---|
| **Precision** | 0.46 | **0.88** | 0.70 |
| **Recall, paved** (6.88 km) | 0.88 | **0.92** | 0.88 |
| Recall, under construction (0.48 km) | 0.20 | 0.12 | |
| Recall, not visible in the photo (2.18 km) | 0.08 | 0.02 | |
| Recall, all new streets (9.54 km) | 0.66 | 0.67 | |

| All streets, pilot area | Baseline | U-Net |
|---|---|---|
| Precision | 0.81 | 0.97 |
| Recall on streets already in the 2022 map | 0.92 | 0.97 |

![U-Net result](docs/unet.jpg)

Blue: found. Pink: missed. Orange: false alarm. The same picture for the baseline is
[docs/baseline.jpg](docs/baseline.jpg). All numbers are in [docs/results](docs/results).

- **Value:** on the day of the photo, 2.18 km of paved new streets were not yet in OSM. The U-Net
  finds 75% of them (1.6 km).
- **False alarms:** about 670 m of the 790 m of false alarms is one real farm road that OSM does not
  have. The field edges that confused the baseline are gone.
- **Misses:** most missed streets are bare soil in the photo. Among paved streets, the model misses
  parts of the building site, and one side of wide roads that OSM draws as two lines.

## Limitations

- The date of an OSM edit is not the date a street was built.
- The photo is from August 2024. Later construction cannot be seen in it.
- The test is one area of 7 km² with 9.5 km of new streets, so the scores have a wide margin.
- The pilot area was not used for training or tuning, but it did influence choices: the baseline code
  was debugged on its photo, and training areas were picked for the kinds of places where the
  baseline failed. The scores may be slightly optimistic.
- One Texas suburb does not represent other cities, seasons or snow.

## Next steps

1. Score the second model once on a new area. The first U-Net drew one line for the two sides of a
   divided road, because our labels left the space between them undefined. A second output now learns
   a thin centre line. In a small check on the development area, recall went from 0.90 to 0.97 with
   the same precision. The final test is in west San Antonio (`configs/test_san_antonio.yaml`), a
   city that no model has seen. See [docs/literature.md](docs/literature.md).
2. Turn the detected pixels into street lines, rank them for a reviewer, and publish an API and a
   map.

## Development

```bash
uv run ruff check .
uv run pytest
```

Code: MIT licence. Files derived from OSM stay under the ODbL.
