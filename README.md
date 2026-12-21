# UVMDD: Underwater Visual–Sonar Modality Degradation Dataset

UVMDD is described in the manuscript **MDVSDet: Modality Degradation-Aware Visual–Sonar Fusion for Underwater Object Detection**.

[Browse sample data](UVMDD_demo/) · [Selected code](code/) · [Request the full dataset](#how-to-access-the-full-dataset)

## Summary of UVMDD

1. The MDVSDet manuscript reports **3,240 optical–sonar image pairs** for underwater object detection. The four target categories are sphere, cube, cone, and wrench.
2. We collected the data in an anechoic test pool measuring 30 m × 15 m × 10 m using a FindROV H30 equipped with an HC1000 underwater camera and a C900 imaging sonar. Each pair consists of the optical and sonar views cropped from the same frame of the acquisition screen recording.
3. We annotated bounding boxes separately in each view. An object may be visible in only one view, so the two images can have different numbers of boxes. The primary detection task evaluates predictions in optical image coordinates.
4. Object-level degradation labels cover **overexposure, blur, and low contrast** in optical images and **weak echoes and clutter** in sonar images. These labels allow researchers to study how detection and fusion perform when either sensor provides less reliable observations.

The manuscript reports the following split by continuous recording. Each sequence belongs to one split.

| Split | Image pairs | Optical boxes | Sonar boxes |
| --- | ---: | ---: | ---: |
| Training | 1,944 | 8,544 | 7,594 |
| Validation | 648 | 1,848 | 1,526 |
| Test | 648 | 1,846 | 1,646 |
| **Total** | **3,240** | **12,238** | **10,766** |

The reported test set contains 292 pairs with both views clear, 194 with only the optical view degraded, and 162 with only the sonar view degraded.

## How to access the full dataset

UVMDD images and annotations, including the public sample, are for **non-commercial research only**. Access to the full dataset requires a signed agreement, verification of current academic affiliation, and approval of the proposed research.

1. Download and read the [UVMDD Data Use Agreement (PDF)](https://raw.githubusercontent.com/MiLanZuo/UVMDD/main/UVMDD_Data_Use_Agreement.pdf).
2. Complete the application on page 2. Describe your research question, how you will use UVMDD, and your expected outputs. Students must include their supervisor's name and institutional email.
3. Apply from your **institutional email** and provide an **official university or research institute webpage** confirming your name, role, and current affiliation. If either is unavailable, attach a dated letter on institutional letterhead confirming your role and project. Your supervisor, department head, or research office must sign the letter and provide an institutional email for verification.
4. Sign and date the agreement electronically or by hand. Email both pages and any required letter to [025032910061@sjtu.edu.cn](mailto:025032910061@sjtu.edu.cn?subject=UVMDD%20Dataset%20Access%20Request) with the subject `UVMDD Dataset Access Request`. Submit one application per researcher.

The UVMDD reviewer assesses each request and may contact the institution to verify the application. Approved applicants receive access instructions by email. Please send signed forms and supporting documents privately by email.

## Public sample and code

The [demo](UVMDD_demo/) contains three pairs from one recording in the MDVSDet development data. Each pair shows all four categories. The annotations were prepared with algorithmic assistance. These examples illustrate the annotation format and have no assigned split in this release.

| Observation condition | Optical image | Sonar image | Object-level labels |
| --- | --- | --- | --- |
| Both clear | [View](UVMDD_demo/Vis/imgs/V01_005106.png) | [View](UVMDD_demo/Sonar/imgs/V01_005106.png) | All four targets clear |
| Optical degradation | [View](UVMDD_demo/Vis/imgs/V01_004945.png) | [View](UVMDD_demo/Sonar/imgs/V01_004945.png) | Overexposure and low contrast on the sphere, blur on the cube |
| Sonar degradation | [View](UVMDD_demo/Vis/imgs/V01_004425.png) | [View](UVMDD_demo/Sonar/imgs/V01_004425.png) | Weak echo on the cube, clutter around the wrench |

Use [pairs.csv](UVMDD_demo/pairs.csv) to find the two images and label files for each pair. Each YOLO row contains `class_id x_center y_center width height`, normalized to that image's dimensions. Class IDs start at zero and follow [classes.txt](UVMDD_demo/classes.txt). The optical telemetry panel is masked, with the original image sizes and box coordinates preserved.

[degradation.csv](UVMDD_demo/degradation.csv) records five binary flags per target. A value of `1` marks a degradation. Multiple flags can apply to the same target. Each class occurs once per image in these examples, so `pair_id` and `class_id` together identify the target in the demo.

From the repository root, run the [sample checker](code/scripts/check_demo.py) with Python 3 to check the image headers, bounding boxes and degradation labels.

```bash
python code/scripts/check_demo.py
```

The [MDVSDet model source](code/mdvsdet/mdvsdet.py) comes from an earlier development version and includes adaptive query selection, deformable fusion and training losses. This research snapshot depends on PaddlePaddle, NumPy, an RT-DETR checkout under `vendor/rt/ppdet` and pretrained weights for initialization. Full training requires those dependencies and the approved dataset.

## Acknowledgments

We thank the teams who supported the anechoic pool experiments, sensor setup, and annotation review.

## Cite us

If you use UVMDD in your research, please cite the MDVSDet manuscript.

```bibtex
@misc{MDVSDet2026,
  title = {{MDVSDet}: Modality Degradation-Aware Visual--Sonar Fusion for Underwater Object Detection},
  year  = {2026},
  note  = {Manuscript},
  url   = {https://github.com/MiLanZuo/UVMDD}
}
```
