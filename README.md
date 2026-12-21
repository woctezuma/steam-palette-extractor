# Steam Palette Extractor

This repository contains Python code to find the dominant / most common colors in Steam banners.

![Illustration cover][img-cover]

## Usage

### Google Colab (recommended)

Run [`extract_steam_palette.ipynb`][colab-notebook]
[![Open In Colab][colab-badge]][colab-notebook]

### Command-line interface

The CLI requires two matching data files:

- `steam_palette_8.pth`: an RGB PyTorch tensor with shape `(num_games, 8, 3)`;
- `filtered_appids.json`: a JSON list of app IDs in the same order as the palettes.

Download the pre-built files from the `colors` release:

```bash
curl -LO https://github.com/woctezuma/steam-palette-extractor/releases/download/colors/steam_palette_8.pth
curl -LO https://github.com/woctezuma/steam-palette-extractor/releases/download/colors/filtered_appids.json
```

Install the package and run the CLI:

```bash
pip install -e .
steam-palette --image path/to/image.jpg --topk 10
```

The CLI converts both the reference image and the stored RGB palettes to the selected color space. To generate your own data files, follow the "Download images from Steam" and "Compute the palette for each Steam game" sections of the [notebook][colab-notebook].

Available options:

| Option | Description | Default |
|--------|-------------|---------|
| `--image` | Path or URL to the reference image (required) | — |
| `--palette-file` | Path to pre-computed RGB palettes `.pth` file | `steam_palette_8.pth` |
| `--appids-file` | Path to app IDs JSON file | `filtered_appids.json` |
| `--color-space` | Color space: `rgb`, `hsv`, `linear_hsv`, `cielab`, `cieluv` | `linear_hsv` |
| `--palette-distance` | Distance metric: `sum_pairwise_distances`, `hausdorff_distance`, `modified_hausdorff_distance`, `custom_hausdorff_distance` | `custom_hausdorff_distance` |
| `--topk` | Positive number of top matches to display | `10` |
| `--factor-ramp` | Ramp weight factor (index difference) | `1.0` |
| `--factor-source` | Source palette weight factor | `1.0` |
| `--factor-target` | Target palette weight factor | `1.0` |
| `--verbose` | Print detailed output | off |

## Project Structure

```
src/
├── cli.py             # Command-line interface entry point
├── color_utils.py     # Color extraction and color space conversion
├── constants.py       # Constants and default parameters
├── display_utils.py   # Visualization of colors and results
├── distance_utils.py  # Ranking and ground truth evaluation
├── download_utils.py  # Steam CDN URL construction
├── extract_utils.py   # Batch palette extraction from images
├── filter_utils.py    # Filtering app IDs based on downloaded images
├── image_utils.py     # Image loading and palette preparation
├── json_utils.py      # JSON load/save helpers
├── optimize_utils.py  # Gift wrapping processing for optimization
├── optuna_utils.py    # Optuna hyperparameter optimization
├── palette_utils.py   # Palette distance computation
├── score_utils.py     # Weighted score computation
├── trim_utils.py      # Trimming app ID lists
├── url_utils.py       # Steam/EGS URL construction
├── utils.py           # Data loading helpers
└── weight_utils.py    # Weight computation for palette/color matching
tests/
├── test_cli.py            # CLI validation and end-to-end tests
├── test_constants.py      # Tests for constants and default params
├── test_distance_utils.py # Tests for ranking utilities
├── test_download_utils.py # Tests for Steam CDN URL generation
├── test_image_utils.py    # Tests for local image loading and transformation
├── test_json_utils.py     # Tests for JSON helpers
├── test_palette_utils.py  # Tests for palette distance computation
├── test_score_utils.py    # Tests for score computation
├── test_trim_utils.py     # Tests for app ID trimming
├── test_url_utils.py      # Tests for Steam and EGS URL construction
├── test_utils.py          # Tests for data-loading helpers
└── test_weight_utils.py   # Tests for weight computation
```

## Testing

Run the test suite with:

```bash
pip install -e ".[test]"
pytest tests/ -v
```

## Approach

A palette is an ordered list of N colors.
In our case, N is arbitrarily set to 8.

We consider:
- a source palette, typically the palette of the gift wrapping,
- a database of target palettes, typically the palettes of every Steam game.

### Match colors

In order to match palettes, we first need to be able to match colors.

Colors can be represented in the following spaces:
- RGB,
- HSV:
  - raw,
  - linearized,
- CIE LAB,
- CIE LUV.

The distance between colors is the L2 norm in this space.

It is possible to take into account:
- the index of the color in the target palette,
- the difference between the indices of the colors in the source and target palettes.

The objective is to incentivize the matching to colors which are respetively:
- predominant in the target palettes, i.e. with low indices,
- at lease more predominant in the target than in the source palette, i.e. with lower indices.

In the latter case, thresholds can be used in order not to distinguish between target colors which have an index lower than the color in the source palette.

### Match palettes

The distance between palettes can be:
- the Mean Pairwise Distance,
- the Hausdorff distance,
- a modified Hausdorff "distance",
- a custom Hausdorff distance, similar to Minimum Color Difference.

It is possible to take into account:
- the index of the color in the source palette.

The objective is to re-weigh the color distances in order to give more importance to the errors for colors which are predominant in the **source** palette.
The weights can be normalized so that they sum to 1, as the idea is only to re-balance the terms in the error.

As with the matching of colors, it is possible to take into account:
- the index of the color in the target palette,
- the difference between the indices of the colors in the source and target palettes.

Here, in contrast to what was done with the matching of colors, the idea is to penalize rather than incentivize.

As with the matching of colors, thresholds can be used for more subtle touches.

## Results

A benchmark of the parameters used for the palette distance is shown [on the Wiki][benchmark-wiki].

## References

- [`woctezuma/steam-popular-appids`][steam-popular-appids]: popular Steam appIDs,
- [`woctezuma/steam-store-snapshots`][steam-store-snapshots]: a comprehensive list of appIDs downloaded in January 2021,
- [Stack Overflow][stackoverflow]: different approaches to extract the palette of an image.
- Compare colors:
  - Wikipedia: [Red, Green, Blue (RGB)][wiki-rgb]
  - Wikipedia: [Hue, Saturation, Value (HSV)][wiki-hsv] **Caveat**: this is a cylindrical-coordinate representation!
  - Wikipedia: [CIELAB color space (L\*a\*b\*)][wiki-cielab]
  - Wikipedia: [CIELUV color space (L\*u\*v\*)][wiki-cieluv]
- Compare palettes, i.e. **ordered** lists of a few colors:
  - Mean Pairwise Distance [1, 2]
  - Wikipedia: [Hausdorff distance][wiki-hausdorff] [2]
  - Wikipedia: [Modified Hausdorff "distance" (MHD)][wiki-hausdorff-modified] [2, 3] (in French):
    - which is a modification where the **sup** is replaced by an **average**,
    - which is not actually a distance as it does not exhibit the triangle inequality property,
  - Minimum Color Difference (MCD) [1, 2]:
    - which is a modification of the Hausdorff distance where the **sup and max** are replaced by an **average**,
  - In retrospect, in my code, the distance between palettes is assessed by:
    - a modification of the Hausdorff distance where the **sup and max** are replaced by a (weighted) **sum**,
    - **NB**: Using a sum or an average is equivalent if the number of colors in each palette, i.e. the cardinality of each set, is constant.
    - **NB\u00b2**: The weights allow to take advantage of the **order** of colors in the palettes. If one of `exponent` and `factor` is equal to 0, then the weights are all equal to 1, i.e. the weighted sum is simply a sum.
- Articles:
  - [1] Pan, Qianqian, et al. [*Comparative Evaluation of Color Differences between Color Palettes*][paper-pan]. Color and Imaging Conference 2018.
  - [2] Kim, Suzi, et al. [*Dynamic Closest Color Warping to Sort and Compare Palettes*][paper-DCCW]. [SIGGRAPH][siggraph-DCCW] 2021. ([code][github-DCCW])
  - [3] Dubuisson, M-P., et al. [*A modified Hausdorff distance for object matching*][paper-mhd]. ICPR 1994.

<!-- Definitions -->

[img-cover]: <https://github.com/woctezuma/steam-palette-extractor/wiki/img/cover.jpg>
[colab-notebook]: <https://colab.research.google.com/github/woctezuma/steam-palette-extractor/blob/main/extract_steam_palette.ipynb>
[colab-badge]: <https://colab.research.google.com/assets/colab-badge.svg>
[benchmark-wiki]: <https://github.com/woctezuma/steam-palette-extractor/wiki>
[steam-popular-appids]: <https://github.com/woctezuma/steam-popular-appids>
[steam-store-snapshots]: <https://github.com/woctezuma/steam-store-snapshots>
[stackoverflow]: <https://stackoverflow.com/questions/3241929/python-find-dominant-most-common-color-in-an-image/61730849#61730849>
[wiki-rgb]: <https://en.wikipedia.org/wiki/RGB_color_model>
[wiki-hsv]: <https://en.wikipedia.org/wiki/HSL_and_HSV>
[wiki-cielab]: <https://en.wikipedia.org/wiki/CIELAB_color_space>
[wiki-cieluv]: <https://en.wikipedia.org/wiki/CIELUV>
[wiki-hausdorff]: <https://en.wikipedia.org/wiki/Hausdorff_distance>
[wiki-hausdorff-modified]: <https://fr.wikipedia.org/wiki/Distance_de_Hausdorff_modifi%C3%A9e>
[paper-pan]: <https://www.stephenwestland.co.uk/pdf/pan_westland_CIC_2018.pdf>
[paper-DCCW]: <https://doi.org/10.1145/3450626.3459776>
[siggraph-DCCW]: <https://history.siggraph.org/learning/dynamic-closest-color-warping-to-sort-and-compare-palettes-by-kim-and-choi/>
[github-DCCW]: <https://github.com/SuziKim/DCCW>
[paper-mhd]: <https://doi.org/10.1109/ICPR.1994.576361>
