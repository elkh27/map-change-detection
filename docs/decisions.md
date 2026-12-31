# Decisions

Short reasons for choices that a reviewer may ask about.

| Decision | Why | What we give up |
|---|---|---|
| NAIP instead of Toronto aerial photos | Clear reuse terms, two dates (2022, 2024), cloud access without an account | The area is not in Canada; 0.6 m instead of 8 cm |
| NAIP instead of Sentinel-2 | A local street is 8-10 m wide: about 15 pixels in NAIP, about 1 in Sentinel-2 | Fewer photo dates |
| Pinned image and OSM dates | The same input gives the same numbers | Someone must update the dates by hand |
| Compare by distance, not by OSM id | Splitting or redrawing a street changes its id | A new street within 10 m of an old one is missed |
| Service roads are "ambiguous" | A detected parking aisle is not a map error | They must be reported separately |
| No resampling when cropping | Keeps pixels and positions exact, so shifts can be measured later | The crop is up to one pixel larger than the bbox |
| Separate training and test areas | Held-out strips of the same area look much better than a new neighbourhood | Fewer training pixels |
| Baseline before deep learning | Shows if the deep model is worth its cost | About a day of work |
| Ignore the ring 3-12 m from a street | OSM has no reliable street width, so these pixels have no true label | The model never learns exact edges |
| Ignore streets that OSM added after the photo | As "background" they would teach the model to miss exactly the streets we look for | Some training pixels |
| ImageNet weights, no SpaceNet step | SpaceNet is about 8 GB, from a different sensor and with share-alike terms; NAIP areas are closer to the test | Its hand-drawn street labels |
| OSM snapshots in git | Same map for everyone, and Kaggle does not need Overpass | A few MB in the repository |
| U-Net on a 0.6 m photo, scored on the 1.2 m grid | Full detail for the model, the same scoring code as the baseline | One resize step |
| Add a thin centre-line output | The road surface joins the two sides of a divided road; see `literature.md` | One more output to train |
| New test area for the new model | The pilot errors led to this model, so the pilot is no longer an unseen test | More hand labels |
| Three visibility labels for new streets | A street that the photo cannot show is not a model error | Manual work, about 100 pieces |
| Low threshold for suggestions (0.15, not 0.35) | A doubtful line goes to the end of the list, but a line that is never suggested cannot be accepted | A longer list |
| Confidence from two inputs, not a large model | The development area has only 11 wrong lines to learn from, and a reviewer can understand "narrow road, weak surface" | Some accuracy |
| Learn the confidence from all lines, as if the map were empty | Only about 20 lines are really missing from the map there | The percentage is too high where the map is already complete |
| Tell new from old with the photo of 2022, not with OSM dates | The date of an edit is not the date of building | One more photo per area |
| Review page as one offline HTML file | A reviewer needs no server and no account | One reviewer at a time |
| The API serves saved suggestions and never runs the model | A list changes only when there is a new photo, so a prediction per request would be slow and give the same answer | New lists need a pipeline run |
| SQLite, not PostGIS | One server, few writes and no spatial query. With several servers or many cities I would use PostGIS | No spatial index |
| A small second image for the API | It installs 14 packages and no PyTorch or GDAL | Two Dockerfiles |
| The same page for the API and for GitHub Pages | The public demo costs nothing, and there is one page to test | Decisions on the public page stay in the browser |
| Id of a suggestion from its geometry | A decision can never move to another place when the list is made again | A line that moves by a metre must be reviewed again |
| Photo tiles from Planetary Computer | They come from the same photos that the model read, so nothing large is stored here | The map depends on that service |
| Export a file and never write to OpenStreetMap | An upload without a person who checks each street breaks the OSM rules, and the model does not know names, classes or connections | One more manual step |
