# What went wrong with the first U-Net, and what the papers say

## Diagnosis (development area only)

The first U-Net missed 7.1 km of the 68.8 km of streets on the development area.

| Cause | Length |
|---|---|
| The model saw the road surface, but the line was drawn in the wrong place | 6.6 km |
| The model did not see the street | 0.6 km |

Almost all of the first group is divided roads. OSM draws one line for each side, and the pipeline
drew a single line between them. The reason was in our labels, not in the network. Each street had a
12 m "ignore" ring, so where the two sides are 8-16 m apart, 98-100% of the space between them had no
label. The model called 96-98% of that space "road".

## Papers and decisions

"Not read in full" marks papers that were only seen as an abstract or a search result.

| Paper | What it shows | Decision here |
|---|---|---|
| [He 2020, Sat2Graph](https://doi.org/10.1007/978-3-030-58586-0_4) | Segmentation methods fail most clearly on parallel roads, because a road mask cannot hold two close lines | Same error as ours. Fix the target first; a graph model stays an option |
| [Hetang 2024, SAM-Road](https://doi.org/10.48550/arXiv.2403.16051) | Trains on thin lines about 3 pixels (3 m) wide, with no ignored ring mentioned | **Used:** the second output learns a thin centre line, and the space between two sides is background |
| [Batra 2019](https://doi.org/10.1109/CVPR.2019.01063) | Learning road direction as an extra task raises APLS by 3-7 points | Not used yet: it repairs broken roads, and that is not our main error |
| [Kirchhoff 2024, Skeleton Recall](https://doi.org/10.48550/arXiv.2404.03010) | On roads, Dice goes from 78.99 to 79.25 | Not used: the gain on roads is small |
| [Bastani 2021, map update](https://doi.org/10.48550/arXiv.2110.06456) | Comparing with an older photo cuts wrong suggestions from 12% to 3% at 50% recall | Planned for ranking: it can separate a new street from an old farm road |
| [Bastani 2021, MUNO21](https://doi.org/10.48550/arXiv.2110.04690) | Same data as here (NAIP and OSM). No tested method passes 95% precision at 30% recall | Shows how hard the task is. The metric is different, so the numbers cannot be compared with ours |
| [Yin 2025, SAM-Road++](https://doi.org/10.48550/arXiv.2411.16733) (not read in full) | Graph model with a large global dataset | Later option, if the thin target is not enough |
| [Wei 2026, LineGraph2Road](https://doi.org/10.1007/978-3-032-36839-3_36) (not read in full) | Graph transformer that also models overpasses | Later option |

## First check

A small run on a CPU (frozen encoder, 270 steps, four training areas) on the development area:

| Development area | Precision | Recall | F1 |
|---|---|---|---|
| First U-Net, road surface | 0.97 | 0.90 | 0.93 |
| With the centre-line output | 0.98 | 0.97 | 0.97 |

## Final test

The full model was trained on a GPU and scored once in west San Antonio, together with the first
U-Net. Recall on paved new streets went from 0.92 to 0.99, and precision from 0.98 to 0.99. Recall on
streets under construction fell from 0.51 to 0.14.
