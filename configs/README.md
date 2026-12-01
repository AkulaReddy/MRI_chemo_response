# Training configurations

YAML files read by `src/train.py` and `src/vitonly/finetune.py`. Every file inherits from
[`base.yaml`](base.yaml) and changes only what differs. Any value can be overridden on the command line with
`--set key=value`.

| config | model |
|---|---|
| `base.yaml` | shared defaults |
| **Team baseline models** (`python -m src.train --config <name>`) | |
| `b3_vit.yaml` | B3: ViT image-only |
| `b3_vit_supervised.yaml` | B3 with a supervised ImageNet ViT instead of MAE |
| `f1_concat.yaml` | F1: image embedding concatenated with clinical data |
| `f2_attn.yaml` | F2: attention fusion of image and clinical tokens |
| `f2_from_b3.yaml`, `f2_meanpool.yaml`, `f2_mil.yaml`, `f2_no_aux.yaml`, `f2_no_bbox.yaml` | F2 ablations |
| **Main pipeline** (`python -m src.vitonly.finetune --config <name>`) | |
| `vo_base.yaml` | improved image-only ViT |
| `vo_dinov2.yaml` | DINOv2 backbone |
| `vo_fusion.yaml` | improved ViT with attention fusion of clinical data |
| `vo_b3_repro.yaml` | control: the old B3 recipe through the new code |
