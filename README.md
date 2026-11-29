# SelfMAD++
Official implementation of the paper:
> **SelfMAD++: Self-Supervised Foundation Model with Local Feature Enhancement for Generalized Morphing Attack Detection**  
> Marija Ivanovska, Leon Todorov, Peter Peer, Vitomir Štruc

SelfMAD++ is a self-supervised morphing attack detection framework that integrates CLIP with fine-grained spatial reasoning. It fuses vision–language alignment via LoRA-adapted CLIP with a high-resolution convolutional branch guided by segmentation, enabling the model to capture both semantic context and subtle spatial artifacts. The framework is trained end-to-end with a multi-objective loss that balances alignment, segmentation consistency, and classification accuracy.

![model](https://github.com/user-attachments/assets/1353de9c-baa7-4489-bcf6-7d189e837af0)
<p align="center"><em>Figure 1:</em>  Detector overview.</p>

![example](https://github.com/user-attachments/assets/6d00abc6-47a6-4839-afcb-53c49baa7d01)
<p align="center"><em>Figure 2:</em> Top to bottom rows — bona fide training sample, corresponding simulated face morphing attack, and facial region mask.</p>

## Python 3.10 - Dependencies
The model is implemented using PyTorch.  
#### Full list of used libraries:
torch==2.3.1  
torchvision==0.18.1  
opencv-python==4.10.0.84  
albumentations==1.4.10  
albucore==0.0.12  
timm==1.0.19  
segmentation_models_pytorch==0.5.0  
open-clip-torch==3.1.0  
#### Installation:
 The necessary packages can be installed via:
```bash
pip install -r requirements.txt
```

## Dataset configuration
#### Evaluation datasets:
Assumed to have the following directory structure:
```
<path to dataset>/<dataset name>
  └── <subset>      
    └── *.png/*.jpg/*.jpeg
```
The expected `<subset>` directories depend on the `<dataset_name>`:  
- **FRLL**: `raw`, `amsl`, `facemorpher`, `opencv`, `stylegan`, `webmorph`  
- **FRGC**: `raw`, `facemorpher`, `opencv`, `stylegan`  
- **FERET**: `raw`, `facemorpher`, `opencv`, `stylegan`  
- **MorDIFF**: `raw`, `morphs_neutral`, `morphs_smiling`  
- **DiMGreedy**: `raw`, `dim_a`, `dim_c`, `fast_dim`, `fast_dim_ode`, `greedy_dim`, `greedy_dim_s`  
- **MorphPIPE**: `raw`, `morphs`  
- **MorCode**: `raw`, `morphs`  
- **MIPGAN_I**: `raw`, `morphs`  
- **MIPGAN_II**: `raw`, `morphs`

`raw` contains bona fide samples. Each remaining subset contains images from one morphing method. Set the evaluation paths in `data/data_config.yaml` to the cropped datasets.

#### Cropping evaluation images

From the repository root, install the cropper dependencies and pass the original dataset directory:

```bash
python -m pip install dlib-bin==20.0.1.post1 onnxruntime==1.23.2 opencv-python==4.10.0.84
python utils/preprocessing/crop.py -i /path/to/dataset
```

The cropper detects the primary face with SCRFD-10G, finds 81 dlib landmarks, and adds 6% of the landmark box width on the left and right and 6% of its height on the top and bottom. It pads out-of-frame pixels with black and resizes the crop to 512 × 512 with OpenCV Lanczos4.

The command writes lossless PNGs under `/path/to/dataset_cropped` and preserves the subset directories. Use a fresh output directory (`-o PATH`) when replacing a dataset of older JPEG crops. Use `-f` or `--forget` to process the images without writing crops. A failed image is reported by path and the command returns a nonzero status if any image fails.

On first use the script downloads missing checkpoints and verifies their SHA-256 hashes. For offline use, supply local files with `--detector PATH --predictor PATH --no-download`. CPU inference is supported by the installation above. A compatible `onnxruntime-gpu` installation also supports CUDA.

#### Landmarks & Labels:
Landmarks for a dataset can be generated via:
```bash
CUDA_VISIBLE_DEVICES=0,1 python utils/preprocesing/landmarks.py \
-i <path_to_dataset_root> \
```
Labels for a dataset can be generated via:
```bash
CUDA_VISIBLE_DEVICES=0,1 python utils/preprocesing/face_labels.py \
-i <path_to_dataset_root> \
```


#### Training datasets:
Assumed to have the following directory structure:
```
<path to dataset>/<dataset name>     
  └── *.png/*.jpg/*.jpeg

<path to dataset>/<dataset name>_lm
  └── *.npy

<path to dataset>/<dataset name>_lb
  └── *.npy
```

The directories `<dataset_name>_lm` and `<dataset_name>_lb` contain the extracted landmarks and the corresponding labels, respectively. The expected paths can be adjusted in `data/data_config.yaml`.

#### Additional training/evaluation datasets:
- Must follow the directory structures defined above  
- Paths must be specified in `data/data_config.yaml`  
- Training datasets require precomputed **landmarks** and **labels**  
- Evaluation datasets require **cropped image inputs**  
- Landmarks, labels, and crops can be generated with the helper scripts in `utils/preprocessing`


## Training     
During training checkpoints and logs are saved in the path specified in `data/data_config.yaml`. The training script can be run with:
```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
-m <model_type> \
-b <batch_size> \
-e <num_epochs> \
-t <train_dataset> \
-lr <learning_rate> \
-n <session_name> \
<--forget>
```
- `<model_type>` is one of `TIMMModel`, `HRNetSeg`, `CLIPVision`, `CLIPDual` or `SelfMAD++`
- `<train_dataset>` is one of `SMDD`, `FF++`, `FRGC`, `FRLL`, `ONOT` or `FLUXSynID`
- `<--forget>` disables saving of logs and checkpoints.

## Evaluation
The evaluation script can be run with:
```bash
CUDA_VISIBLE_DEVICES=0,1 python eval.py \
-p <path_to_checkpoint>
```

## Checkpoints
Different models trained on SMDD:

| TIMMModel | HRNetSeg | CLIPVision | CLIPDual | SelfMAD++ | 
| --------- | -------- | ---------- | -------- | --------- |
| [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/Ea6KQtESTBFBvAi6E46tpWIBqQ-EamQbp1GzC9IumgcEOA?e=HX1OsA) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EaDRPZApGSJApWksNj4h5lUBVAKWjnMnhTBtMQcP7LhRnA?e=GWAuGX) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/Ee7KxzzX1oZMq04jIXkBXL8Bfcz5WuE16nO2OQVn_6J8hQ?e=A4vmsq) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EXdg1ce6bpBIkzsi3mNN2XcBOu3sRvW2x0RdvLGRVoQSTA?e=IZZ7mf) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EXPI80C7nVJGm8L130BWR2IBhcaUoDusyDMBYtXdJxgnHQ?e=oJRNNV) |

SelfMAD++ model trained with different datasets:
| SMDD | SMDD w/o augments| FRGC | FRLL | FaceForensics++ | ONOT | FLUXSynID |  
| ---- | -----------------| ---- | ---- | --------------- | ---- | --------- |
| [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EXPI80C7nVJGm8L130BWR2IBhcaUoDusyDMBYtXdJxgnHQ?e=D4OiAr) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/ESk6lGqDvaNEqmhe2I19hMEBl62_WnKkpCJzEMhkfHgS6w?e=TkqYIx) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/ESoOdu-IHqxNv2tZZ0kLL84Bmemb17dBtm4ImuGkYjl6aA?e=9a1Ajb) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EU1BcLbWOD9KrT6EGJG1cTIBSW9hq8iSkIkGWk46BEyY0g?e=nyRNaa) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EQ1E4_8NcMtIvWz0xd_XgDoB8URmLxXF3zMpwMU3UXKLLw?e=G4IE4h) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EbQNfonN4HVHrdJxBfEHdiwBR1J1Ik8bYks9Te3Rshtteg?e=2dKMbp) | [Link](https://unilj-my.sharepoint.com/:u:/g/personal/leon_todorov_fe1_uni-lj_si/EeLT-ElIRgNIuVqV7uzVypgBouOl8VbdrfkaRqtLGF1w0g?e=xIM6bq) |
## Citation
If our work contributes to your research, we would appreciate it if you cite our paper:
```bibtex
@article{IVANOVSKA2026103921,
title = {SelfMAD++: Self-supervised foundation model with local feature enhancement for generalized morphing attack detection},
journal = {Information Fusion},
volume = {127},
pages = {103921},
year = {2026},
issn = {1566-2535},
doi = {https://doi.org/10.1016/j.inffus.2025.103921},
url = {https://www.sciencedirect.com/science/article/pii/S1566253525009832},
author = {Marija Ivanovska and Leon Todorov and Peter Peer and Vitomir Štruc},
keywords = {Morphing attack detection (MAD), Face biometrics, Deep learning, Foundation models, Self-supervised learning, Localized visual reasoning},
abstract = {Face morphing attacks pose a growing threat to biometric systems, exacerbated by the rapid emergence of powerful generative techniques that enable realistic and seamless facial image manipulations. To address this challenge, we introduce SelfMAD++, a robust and generalized single-image morphing attack detection (S-MAD) framework. Unlike our previous work SelfMAD, which introduced a data augmentation technique to train off-the-shelf classifiers for attack detection, SelfMAD++ advances this paradigm by integrating the artifact-driven augmentation with foundation models and fine-grained spatial reasoning. At its core, SelfMAD++ builds on CLIP–a vision-language foundation model–adapted via Low-Rank Adaptation (LoRA) to align image representations with task-specific text prompts. To enhance sensitivity to spatially subtle and fine-grained artifacts, we integrate a parallel multi-scale convolutional branch specialized in dense, multi-scale feature extraction. This branch is guided by an auxiliary segmentation module, which acts as a regularizer by disentangling bona fide facial regions from potentially manipulated ones. The dual-branch features are adaptively fused through a gated attention mechanism, capturing both semantic context and fine-grained spatial cues indicative of morphing. SelfMAD++ is trained end-to-end using a multi-objective loss that balances semantic alignment, segmentation consistency, and classification accuracy. Extensive experiments across nine standard benchmark datasets demonstrate that SelfMAD++ achieves state-of-the-art performance, with an average Equal Error Rate (EER) of 3.91 %, outperforming both supervised and unsupervised MAD methods by large margins. Notably, SelfMAD++ excels on modern, high-quality morphs generated by GAN and diffusion–based morphing methods, demonstrating its robustness and strong generalization capability. SelfMAD++ code and supplementary resources are publicly available at: https://github.com/LeonTodorov/SelfMADpp.}
}
