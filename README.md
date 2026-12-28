# Map change detection

Find streets that an aerial photo and OpenStreetMap (OSM) disagree about, and rank them for a
human reviewer.

<!-- After the first run: copy outputs/pflugerville_ne_overlay.png to docs/overlay.png, then
     replace this comment with: ![Aerial photo and OSM streets](docs/overlay.png) -->

**Status: day 1.** This is the data pipeline only. There is no detection model yet.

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

The first run downloads the data. Later runs use the files in `data/`. The picture is saved in
`outputs/`.

## Data

| Data | Detail | Licence |
|---|---|---|
| USDA NAIP aerial photo | 2024-08-21, 0.6 m per pixel, RGB + near infrared, from Microsoft Planetary Computer | Public domain; credit USDA |
| OpenStreetMap | Snapshots of 2022-06-11, 2024-08-21 and 2026-12-01, from the Overpass API | ODbL; credit "© OpenStreetMap contributors" |

Pilot area: about 7 km² in north-east Pflugerville, Texas. A whole neighbourhood was built here
between the 2022 and 2024 photos, so the area has real map changes, not only simulated ones. It is
reserved for evaluation and is never used for training.

## Method so far

1. Read only the needed window of the NAIP image, on its original pixel grid.
2. Get OSM streets as they were on three fixed dates.
3. Find streets added since the oldest date by distance (10 m), not by OSM id, because editors
   split and redraw streets.
4. Keep service roads and tracks apart. OSM often leaves them out on purpose, so they are not
   errors.

## Results

None yet. Precision and recall will be reported here for a simple baseline and for the deep model,
on areas the models have not seen.

## Limitations

- The date of an OSM edit is not the date a street was built.
- The photo is from August 2024. Later construction cannot be seen in it.
- One Texas suburb does not represent other cities, seasons or snow.

## Next steps

Hand-label a small test area, then measure a simple baseline without deep learning.

## Development

```bash
uv run ruff check .
uv run pytest
```

Code: MIT licence. Files derived from OSM stay under the ODbL.
