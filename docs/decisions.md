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
| Three visibility labels for new streets | A street that the photo cannot show is not a model error | Manual work, about 100 pieces |
