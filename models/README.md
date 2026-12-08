# Liveness models (not in git)

Download them with `just models '<presigned URL>'` (the S3 archive in `release.json`; see the main
README, section Models). The engine reads them from this folder and never downloads them while
running jobs; a missing file fails liveness jobs with "liveness model weights not found".

| File | Model | Size | SHA-256 |
|---|---|---|---|
| `densenet121_focal_model_epoch_best.pth` | DenseNet-121 liveness classifier (focal loss), input 800 | 28.3 MB | `74bde792174c53e2b9d1e85f52262b22aae44eef442da15503d990ed8432b408` |
| `se_resnext50_focal_model_epoch_best.pth` | SE-ResNeXt-50 liveness classifier (focal loss), input 800 | 102.4 MB | `c8a5672c0dd21fb0b50af91c443a866837ee24e71ed894547bd3ad52eadae0dd` |

Source: trained in-house; copied from `AIENDORSE_BE/V1.2/ASSETS/modals/LIVENESS_DETECTION/models/`.
There is no public copy: the S3 archive is the backup. The engine averages the two (the legacy
ensemble `densenet121_focal.yaml` + `se_resnext50_focal.yaml`).
