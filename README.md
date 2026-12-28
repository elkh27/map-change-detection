# Map change detection

Find streets that an aerial photo and OpenStreetMap (OSM) disagree about, and rank them for a
human reviewer.

![Aerial photo and OSM streets](docs/overlay.png)

**Status: day 3.** Data pipeline, hand labels, a scored baseline and U-Net training code. The U-Net has
no test score yet.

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
uv run mapchange unet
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

Baseline without deep learning, trained on the development area and scored on the pilot area:

| Test | Precision | Recall |
|---|---|---|
| All streets, held-out strips of the development area | 0.91 | 0.83 |
| All streets, pilot area (recall on streets already in the 2022 map) | 0.81 | 0.92 |
| **New streets, pilot area** | **0.46** | **0.66** |

Recall on new streets depends on what the photo can show:

| Hand label | Length | Recall |
|---|---|---|
| Paved | 6.88 km | 0.88 |
| Under construction | 0.48 km | 0.20 |
| Not visible | 2.18 km | 0.08 |

![Baseline result](docs/baseline.jpg)

Blue: found. Pink: missed. Orange: false alarm.

- The baseline finds most paved streets, but more than half of its suggestions are wrong. Most false
  alarms are field edges, dirt tracks and the border of the construction site.
- Some orange lines follow a real farm road that OSM does not have, so precision against OSM is a
  little lower than the true precision.
- On the day of the photo, 2.18 km of paved new streets were visible but not yet in OSM. This is the
  value a working system could add.

## Limitations

- The date of an OSM edit is not the date a street was built.
- The photo is from August 2024. Later construction cannot be seen in it.
- The features and settings were debugged on the pilot photo before the final split, so its scores
  may be slightly optimistic.
- One Texas suburb does not represent other cities, seasons or snow.

## Next steps

Train a U-Net and score it once on the same area. Target, set before training: precision on new
streets of at least 0.70, with recall on paved streets no lower than 0.88.

## Development

```bash
uv run ruff check .
uv run pytest
```

Code: MIT licence. Files derived from OSM stay under the ODbL.
