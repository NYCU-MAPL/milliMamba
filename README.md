#  milliMamba: Specular-Aware Human Pose Estimation via Dual mmWave Radar with Multi-Frame Mamba Fusion

This is the official implementation of [milliMamba: Specular-Aware Human Pose Estimation via Dual mmWave Radar with Multi-Frame Mamba Fusion](https://arxiv.org/abs/2512.20128)

Please cite our WACV 2026 paper if our paper or implementation is helpful for your research:
```
@InProceedings{Kini_2026_WACV,
    author    = {Kini, Niraj Prakash and Tsai, Shiau-Rung and Lin, Guan-Hsun and Peng, Wen-Hsiao and Ma, Ching-Wen and Hwang, Jenq-Neng},
    title     = {milliMamba: Specular-Aware Human Pose Estimation via Dual mmWave Radar with Multi-Frame Mamba Fusion},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {March},
    year      = {2026},
    pages     = {1481-1490}
}
```

## Preparation

Setup the conda environment

```
conda create -n millimamba python=3.10.13 pip=24.2 -y
conda activate millimamba
conda install pytorch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 pytorch-cuda=12.1 numpy=1.26.2 -c pytorch -c nvidia -y
pip install -r models_mamba_encoder/vim_requirements.txt
pip install -e models_mamba_encoder/causal-conv1d # This will run for a while; it is not stuck.
pip install -e models_mamba_encoder/mamba-1p1p1 # This will run for a while; it is not stuck.
conda install -c anaconda -c conda-forge -c comet_ml comet_ml -y
pip install opencv-python-headless==4.10.0.84 pycocotools cplxmodule numpy==1.26.2
```

Create the directories needed

```
mkdir logs visualization
```

We conduct experiments on the [TransHuPR](https://bmvc2024.org/proceedings/686/) dataset.

Specify the root of dataset TransHuPR in YOUR_CONFIG.yaml -> DATASET -> dataDir and YOUR_CONFIG.yaml -> DATASET -> rawDataDir

Replace coco.py and cocoeval.py of the installed pycocotools with misc/coco.py and misc/cocoeval.py respectively

```
PYCOCO=$(python -c "import os, pycocotools; print(os.path.dirname(pycocotools.__file__))")
cp misc/coco.py misc/cocoeval.py $PYCOCO/
```

The results are logged to [Comet](https://www.comet.com/). Specify YOUR_CONFIG.yaml -> EXPERIMENT -> name, api_key, project_name and workspace

## Training
Select the model with two radars or one radar
```
# Two radars (horizontal + vertical)
cp tools/run_two_radars.py tools/run.py

# One radar (vertical)
cp tools/run_one_radar.py tools/run.py
```

```
python main.py --config <YOUR_CONFIG>.yaml --dir <YOUR_DIR>
```
YOUR_DIR specifies the directory that will be saved in logs/

e.g.
```
python main.py --config mscsa_prgcn.yaml --dir milliMamba_2radars -sr 10
```

To facilitate the training speed, you may set -sr 10 to the training command

## Evaluation
```
python main.py --dir <YOUR_DIR> --config <YOUR_CONFIG>.yaml --eval --keypoints
```
YOUR_DIR specifies the directory that will be loaded from logs/ (use the same tools/run.py as in training)

The loaded weight should be named as 'model_best.pth'

--keypoints prints the AP of each keypoint
