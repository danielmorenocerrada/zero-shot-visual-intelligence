# Exploratory Data Analysis

The EDA package inventories a labeled image directory, reports integrity findings, and summarizes how classes are represented. The [Packeat notebook](../../notebooks/packeat_segmentation_train_discovery.ipynb) loads one directory and presents Discovery, Integrity, and Class Distribution in that order. Select the project's existing Python environment as the notebook kernel.

## Input and workflow

```mermaid
flowchart TB
    accTitle: Dataset analysis workflow
    accDescr: A dataset directory goes through the YOLO Segmentation parser into EDA, which contains three implemented analyses and four empty spaces for future modules.

    dataset["Dataset directory"] --> parser["YOLO Segmentation parser"]
    parser --> eda

    subgraph eda [EDA]
        direction TB
        discovery["Discovery"]
        integrity["Integrity"]
        distribution["Class Distribution"]
        reserved_one["            "]
        reserved_two["            "]
        reserved_three["            "]
        reserved_four["            "]

        discovery ~~~ reserved_one
        integrity ~~~ reserved_two
        distribution ~~~ reserved_three
        distribution ~~~ reserved_four
    end

    classDef reserved stroke-dasharray: 5 4
    class reserved_one,reserved_two,reserved_three,reserved_four reserved
```

The [YOLO Segmentation parser](../../src/eda/parsers/yolo_segmentation.py) reads a flat directory with images and UTF-8 `.txt` labels side by side. It pairs files by exact filename stem. Each nonblank label row contains a non-negative integer class ID followed by at least three normalized `(x, y)` coordinate pairs.

The notebook calls `read_yolo_segmentation(directory)` once. The result contains a `ParsedDataset` inventory in `dataset.discovery`, as well as detailed polygons and parser findings for Integrity. Discovery and Class Distribution both use the same inventory and can run before Integrity.

| Analysis | What it reports | Entry point |
| --- | --- | --- |
| [Discovery](../../src/eda/discovery.py) | Image and annotation file counts and sizes, image formats, annotation coverage, accepted instances, and observed class IDs. | `summarize_dataset(dataset.discovery)` |
| [Integrity](../../src/eda/integrity.py) | Image decoding failures, missing or ambiguous file pairings, orphan or unreadable labels, malformed rows, out-of-bounds coordinates, invalid or degenerate polygons, duplicate annotations, and images with no valid objects. | `validate_integrity(dataset, valid_class_ids=...)` |
| [Class Distribution](../../src/eda/class_distribution.py) | Images and instances per class, two imbalance ratios, a histogram of distinct classes per image, and a class co-occurrence matrix. | `summarize_class_distribution(dataset.discovery)` |

Integrity findings include the relevant file and, where available, the one-based annotation line. Pass an authoritative collection of class IDs to enable the membership check. The Packeat notebook defaults to `None`, which marks that check as unevaluated. `validate_integrity` returns findings and leaves the input files and discovery inventory intact.

## How to read the class distribution

| Statistic | Counting rule |
| --- | --- |
| Images per class | An image counts once for each distinct class it contains. The percentage uses all images with an annotation association as its denominator. |
| Instances per class | Each accepted row contributes one instance, including repeated class IDs within an image. |
| Class imbalance | Divide the largest count by the smallest among observed classes. The image and instance ratios each display their maximum and minimum counts with all corresponding class IDs, including ties. A single observed class gives `1`. With zero observed classes, the ratio is undefined. |
| Classes per image | Count how many associated images contain each number of distinct classes. The zero bin includes associated images with no accepted rows. Images with no annotation association are counted separately. |
| Co-occurrence | Count each distinct class pair once per image. The matrix is symmetric, and its diagonal shows the number of images containing each class. |

An accepted row belongs to an unambiguously paired image, meets the parser's row-format requirements, and has finite coordinates in `[0, 1]`. Discovery and Class Distribution retain all parser-accepted rows regardless of Integrity findings. A duplicate annotation or a polygon that fails the geometry checks can therefore contribute to the distribution. A paired label that is empty, unreadable, or contains only rejected rows can appear in the zero-class bin.

## Current scope

Class Distribution analyzes one directory and reports only observed class IDs. Cross-split comparison, class names and absent classes from a catalogue, and counts adjusted using Integrity findings are outside the current analysis.
