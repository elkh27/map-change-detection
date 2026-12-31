# Map change detection

Find streets that an aerial photo and OpenStreetMap (OSM) disagree about, and rank them for a
human reviewer.

[![Map of the suggestions](docs/map.jpg)](https://elkh27.github.io/map-change-detection/map/)

**[Open the live map](https://elkh27.github.io/map-change-detection/map/)** (your decisions stay in your
browser). Pink: streets built between the 2022 and 2024 photos. Yellow: older streets that the map had
missed.

**Result:** in a city that the model had never seen, it found 99% of the new paved streets, and 99%
of the street length it suggested was correct. A baseline without deep learning reached 66% and 64%.

## Business question

A missing street makes routing, pickup points and ETAs wrong. Checking a whole city by eye is slow.
Which places should a map editor look at first?

## Run it

```bash
docker compose up --build
```

Then open <http://localhost:8000>. This starts the map and the API with the published suggestions. It
needs no model and no photo download. The API stores decisions in SQLite, and they survive a restart.
Interactive API documentation is at <http://localhost:8000/docs>.

| Request | What it does |
|---|---|
| `GET /data/lists.json` | All lists, with the number of decisions |
| `GET /data/{list}.geojson?kind=new_street&min_confidence=0.9` | Ranked suggestions as GeoJSON |
| `PUT /data/{list}/decisions/{id}` | Save `accept`, `reject` or `unsure` |
| `GET /data/{list}/decisions.csv` | Download the decisions |

### From an accepted street to OpenStreetMap

The tool never writes to OpenStreetMap. The export button saves the accepted streets as GeoJSON, for a
map editor who opens them in JOSM or makes a MapRoulette challenge. That person draws the street, joins
it to its neighbours and adds the name. Streets that OpenStreetMap already has are left out. A large
upload needs a discussion with the local community first
([import guidelines](https://wiki.openstreetmap.org/wiki/Import/Guidelines)).

### Run the pipeline

Download the photos and the OSM streets of the pilot area:

```bash
uv sync
uv run mapchange data --config configs/pilot.yaml
```

The same in Docker: `docker compose run --build --rm pipeline`.

Train the baseline on the development area and score it on the pilot area:

```bash
uv run mapchange data --config configs/dev.yaml
uv run mapchange baseline
```

Get the trained U-Net (98 MB) and score it:

```bash
uv sync --extra deep
uv run mapchange model
uv run mapchange data --config configs/test_san_antonio.yaml
uv run mapchange unet --config configs/test_san_antonio.yaml
```

Or train it again. This takes a GPU, for example a free one on Kaggle
(`notebooks/train_kaggle.ipynb`):

```bash
uv run mapchange train-data
uv run mapchange train --model models/my_unet.pt
```

Make the ranked list and the review page. The second command is a test, because it pretends that the
map is still the 2022 one:

```bash
uv run mapchange data --config configs/pilot.yaml
uv run mapchange suggest --config configs/pilot.yaml --map before
uv run mapchange suggest --config configs/pilot.yaml --map after
```

Open the `.html` file from `outputs/` in a browser. It works offline. Accept or reject with the keys
1 and 2, download the decisions and put the CSV in `labels/`. The next run then reports how many of
the first suggestions you accepted. The `.geojson` file opens in QGIS.

Write the lists of all three areas to the public map in `docs/map` (first run the data step for each
area):

```bash
uv run mapchange publish
```

The first run downloads the data. Later runs use the files in `data/`. The picture is saved in
`outputs/`.

## Data

| Data | Detail | Licence |
|---|---|---|
| USDA NAIP aerial photo | August to November 2024, and June 2022 for the development and test areas, 0.6 m per pixel, RGB + near infrared, from Microsoft Planetary Computer | Public domain; credit USDA |
| OpenStreetMap | Snapshots of June 2022, the photo date and 2026-12-01, from the Overpass API | ODbL; credit "© OpenStreetMap contributors" |

Pilot area: about 7 km² in north-east Pflugerville, Texas. A whole neighbourhood was built here
between the 2022 and 2024 photos, so the area has real map changes, not only simulated ones. It is
never used to train or tune a reported model.

Development area: the west side of Pflugerville, more than 1 km away. The baseline is trained and
tuned here. The U-Net is only tuned here.

Second test area: about 8 km² in west San Antonio, with 25 km of new streets. It was chosen and
labelled before any model was run on it.

![Aerial photo and OSM streets](docs/overlay.png)

*Pilot area. Blue: in OSM in 2022. Pink: added since then. Yellow: service roads and tracks.*

Training areas for the U-Net: six areas in towns around Austin, listed in `configs/train.yaml`. The
code refuses a training area that is closer than 1 km to the development or pilot area.

OSM snapshots are kept in `data/`, so every run uses the same map. Photos are downloaded.

## Method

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
   It has two outputs: the road surface and a thin centre line.
7. Test: pretend that the map is still the 2022 one and check which newer streets are found. New
   streets are labelled by hand as paved, under construction or not visible in the photo.
8. Suggestions: thin the centre-line score to one pixel, turn it into lines that end at junctions,
   and remove what the map already has. Each remaining line is one suggestion.
9. Confidence: a logistic regression on two values, the road surface score and the road width. It is
   learned on the development area only. Suggestions are sorted by it.
10. Age: the model also reads the 2022 photo. A road that is in both photos is an old road that the
    map has missed. A road that is only in the 2024 photo is new.
11. The other direction: mapped streets where the model sees no street are listed too.

## Results

Each test pretends that the map is still the 2022 one. All methods use the same scoring code. Before
each U-Net test, the labels and the target were committed. No model was tuned on a test area.

### Final test: west San Antonio

![Streets found in west San Antonio](docs/unet_center.jpg)

*Blue: found. Pink: missed, mostly not paved yet in the photo. Orange: false alarm.*

| New streets | Baseline | First U-Net | U-Net with centre line |
|---|---|---|---|
| **Precision** | 0.64 | 0.98 | **0.99** |
| **Recall, paved** (19.8 km) | 0.66 | 0.92 | **0.99** |
| Recall, under construction (3.8 km) | 0.00 | **0.51** | 0.14 |
| Recall, not visible in the photo (1.5 km) | 0.00 | 0.00 | 0.00 |
| Recall, all new streets (25.1 km) | 0.52 | 0.80 | 0.80 |

- **Value:** on the day of the photo, 2.6 km of paved new streets were not yet in OSM. The final model
  finds 98% of them. The first U-Net finds 81%.
- **What improved:** the first U-Net drew one line for the two sides of a divided road. The centre
  line fixes this. [docs/literature.md](docs/literature.md) has the diagnosis and the papers used.
- **What got worse:** the final model mostly ignores streets that are not paved yet. For routing this
  is often the right answer, but a tool that should warn early about new building sites would lose
  something. That is why recall over all new streets did not change.

### First test: north-east Pflugerville

| New streets | Baseline | First U-Net | Target |
|---|---|---|---|
| **Precision** | 0.46 | **0.88** | 0.70 |
| **Recall, paved** (6.9 km) | 0.88 | **0.92** | 0.88 |
| Recall, all new streets (9.5 km) | 0.66 | 0.67 | |

About 670 m of the 790 m of false alarms is one real farm road that OSM does not have. The centre-line
model is not scored here as a test, because the errors in this area led to that model.

### Ranked suggestions

![Review page with the 2022 and 2024 photos side by side](docs/review.jpg)

*The review page. The street under the pink line is in the 2024 photo and not in the 2022 photo.*

The map is again the 2022 one, and a suggestion is correct if OSM has a street there today.

| Area | Suggestions | Correct, random order | First 10 | First 20 | First 50 |
|---|---|---|---|---|---|
| Development area | 20 | 0.60 | 0.90 | 0.60 (whole list) | |
| North-east Pflugerville | 62 | 0.76 | 1.00 | **1.00** | 0.90 |
| West San Antonio | 128 | 1.00 | 1.00 | **1.00** | 1.00 |

- **New or missed for years?** In north-east Pflugerville, 36 suggestions are new since 2022 and 26 are
  older streets that the map had missed. As a check, the model looked for the 162 street sections of
  the 2022 map in the 2022 photo, and it saw all of them. This tests only one side: it does not
  measure how often a really new street is called old.
- **Is the percentage honest?** In north-east Pflugerville, 45 suggestions had a confidence above 90%,
  and 98% of them were correct. 14 were below 50%, and 14% of them were correct. In San Antonio, all
  8 suggestions below 90% were correct too, so there the percentage was too low.
- **These scores are not a new test.** The model had already been scored on both areas, and I looked at
  wrong suggestions in Pflugerville before I added the road width.
- **Human review:** the decisions for the Pflugerville list are in
  [labels](labels/pflugerville_ne_review_before.csv). They were made after the OSM comparison was
  known, and some were corrected in a second pass, so they are not an independent score.
- **San Antonio says nothing about the ranking**, because the list had no wrong suggestion.
- **With the OSM map of today** there are 9 suggestions in the development area, 15 in Pflugerville and
  none in San Antonio. The ones I looked at are paths, farm roads, building-site tracks and short street ends. By now OSM has the new streets, so the
  tool is useful soon after a new photo and not two years later.
- **The other direction:** of the new streets that the tool calls "not in the photo", the hand labels
  agree for 27 of 31 pieces in Pflugerville and 48 of 50 in San Antonio.

Pictures: [baseline](docs/baseline.jpg), [first U-Net](docs/unet.jpg). All numbers are in
[docs/results](docs/results).

## Limitations

- The confidence says how much a line looks like a street. It does not know how complete the map is.
  In a well-mapped area even a suggestion with a high confidence is often a path or a farm road.
- The API has no login. It is made for one team on one computer, and compose opens it only there.
- The map loads the photos from Microsoft Planetary Computer, so it needs an internet connection.
- Lines that touch the border of the study area are left out of the suggestions.
- The date of an OSM edit is not the date a street was built.
- The photos are from August to November 2024. Later construction cannot be seen in them.
- The two test areas cover 15 km² in total. Both are growing suburbs in Texas, so the scores say
  little about old city centres, other countries or snow.
- The visibility labels were made by one person.
- A match means "within 6 m of the OSM line". The scores do not check that streets are connected, so
  they are not comparable with APLS or TOPO scores in papers.
- In the first test, the baseline code was debugged on the photo of the test area, and training areas
  were picked for the kinds of places where the baseline failed. That does not apply to San Antonio.

## Next steps

- Join decisions from several reviewers and measure how often they agree.
- Test a place that is not in Texas, for example with the open aerial photos of Ontario.
- Use reviewed suggestions as new training data, first the rejected paths and farm roads.

## Development

```bash
uv run ruff check .
uv run pytest
```

Code: MIT licence. Files derived from OSM stay under the ODbL.
