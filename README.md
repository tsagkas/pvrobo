<h1 align="center">When Pre-trained Visual Representations Fall Short:<br>Limitations in Visuo-Motor Robot Learning</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2502.03270"><img src="https://img.shields.io/badge/arXiv-2502.03270-b31b1b.svg?style=flat-square)"></a>
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/Python-3.8-3776AB.svg?style=flat&logo=python&logoColor=white"></a>
  <a href="https://github.com/psf/black"><img src="https://img.shields.io/badge/code%20style-black-000000.svg"></a>
  <img src="https://img.shields.io/badge/MuJoCo-2.1.0-blue.svg">
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p align="center">
<b><a target="_blank" href="https://tsagkas.github.io/">Nikolaos Tsagkas </a><sup>1,2</sup>,
<a target="_blank" href="linkedin.com/in/andreas-sochopoulos-abab5417a">Andreas Sochopoulos</a><sup>1</sup>,
<a target="_blank" href="https://danier97.github.io/">Duolikun Danier</a><sup>1</sup>,<br>
<a target="_blank" href="https://homepages.inf.ed.ac.uk/svijayak/"> Sethu Vijayakumar</a><sup>1,2</sup>,
<a target="_blank" href="https://christopherlu.github.io/"> Chris Xiaoxuan Lu</a><sup>3</sup>,
<a target="_blank" href="https://homepages.inf.ed.ac.uk/omacaod/">Oisin Mac Aodha</a><sup>1</sup>
</b></p>
<p align="center">
<sup>1</sup>University of Edinburgh,
<sup>2</sup>Edinburgh Centre for Robotics,
<sup>3</sup>UCL,
</p>
</p>

<p align="center">
  <a href="https://tsagkas.github.io/pvrobo/">🌐 Website</a> | 
  <a href="https://arxiv.org/abs/2502.03270">📝 Paper</a>
</p>


https://github.com/user-attachments/assets/34829258-d09d-499a-9061-09d49e2dd68f


## Abstract
The integration of pre-trained visual representations (PVRs) into visuo-motor robot learning has emerged as a promising alternative to training visual encoders from scratch. However, PVRs face critical challenges in the context of policy learning, including temporal entanglement and an inability to generalise even in the presence of minor scene perturbations. These limitations hinder performance in tasks requiring temporal awareness and robustness to scene changes. This work identifies these shortcomings and proposes solutions to address them. First, we augment PVR features with temporal perception and a sense of task completion, effectively disentangling them in time. Second, we introduce a module that learns to selectively attend to task-relevant local features, enhancing robustness when evaluated on out-of-distribution scenes. Our experiments demonstrate significant performance improvements, particularly in PVRs trained with masking objectives, and validate the effectiveness of our enhancements in addressing PVR-specific limitations.

## Installation

### 1. Dependencies
```
sudo apt update
sudo apt install libosmesa6-dev libgl1-mesa-glx libglfw3
```
### 2. Set up Environment
```
conda env create -f conda_env.yml
conda activate pvrobo
```


:warning: Important: change in `src/cfgs/config.yaml` root_dir to your project root directory.
#### Pytorch
```
conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.6 -c pytorch -c conda-forge
pip install timm==1.0.3
```

### 3. Simulation 
**Install [MuJoCo](http://www.mujoco.org/) version 2.1 and mujoco-py**

1. Please follow the [instructions](https://github.com/openai/mujoco-py#install-mujoco) in the mujoco-py package. 
2. You should make sure that the GPU version of mujoco-py gets built, so that image rendering is fast. An easy way to ensure this is to clone the mujoco-py repository, change [this line](https://github.com/openai/mujoco-py/blob/4830435a169c1f3e3b5f9b58a7c3d9c39bdf4acb/mujoco_py/builder.py#L74) to `Builder = LinuxGPUExtensionBuilder`, and install from source by running `pip install -e .` in the `mujoco-py` root directory. You can also download our [changed mujoco-py package](https://drive.google.com/file/d/1WDUEs1ladlO7iwlRzcVUEjU49QZr32ES/view?usp=sharing) and install from source.

**MetaWorld**

Download the package from [here](https://drive.google.com/file/d/1Gv7qQNWzXjBs-Zek9AdG991qyzB16dJm/view?usp=sharing).
```
pip install -e /path/to/dir/metaworld
```


## Download PVR checkpoints
ResNet-based PVRs and ViT-based ones that are not available in [timm](https://huggingface.co/timm), we load the pre-trained weights from the following checkpoints: 
| Model | Architecture | Highlights | Link |  
| :---: | :---: | :---: |:---: |
| MoCo v2 | ResNet-50 | Contrastive learning, momentum encoder | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/moco_v2_800ep_pretrain.pth.tar) |
| SwAV | ResNet-50 | Contrast online cluster assignments | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/swav_800ep_pretrain.pth.tar) |
| DenseCL | ResNet-50 | Dense contrastive learning, learn local features | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/densecl_r50_imagenet_200ep.pth) |
| VICRegL | ResNet-50 | Learn global and local features | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/resnet50_alpha0.9.pth) |
| VFS | ResNet-50 | Encode temporal dynamics | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/r50_nc_sgd_cos_100e_r5_1xNx2_k400-d7ce3ad0.pth) |
| R3M | ResNet-50 | Learn visual representations for robotics | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/original_r3m.pt) |
| VIP | ResNet-50 | Learn representations and reward for robotics | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/vip.pt) |
| iBOT | ViT-B/16 | Combine self-distillation with MIM | [download](https://github.com/Yingdong-Hu/PVM-Robotics/releases/download/v1.0.0/ibot-vit-b16_checkpoint_teacher.pth) |


After downloading a pre-trained vision model, place it under `PVM-Robotics/pretrained/` folder. Please don't modify the file names of these checkpoints.
## How to use?

### Generate expert demonstrations
Modify in the `./expert_demos/generate.py` file the task names you wish to generate demos for. 
```
python -m expert_demos.generate
```
### Train policies via Behaviour Cloning
Example for training a policy with AFA+TE on DINOv1 features for the `bin-picking-v2` task. See `src/scripts/run.sh` for more variations. 
```
cd ./src
python train_bc.py \
    agent=bc \
    suite=metaworld \
    suite/metaworld_task=bin_picking \
    suite.num_eval_episodes=100 \
    suite.eval_every_frames=80000 \
    suite.num_train_frames=80000 \
    agent.backbone=vit \
    agent.embedding_name=vit_base_patch16_224.dino \
    agent.feat_extraction=per_patch \
    agent.use_proprio=True \
    agent.supervise_proprio=False \
    agent.supervision_mode=None \
    agent.use_tenc=True \
    agent.tenc_dim=64 \
    agent.tenc_scale=100 \
    agent.positional_encoding=False \
    agent.num_heads=12 \
    num_demos=25 \
    batch_size=128 \
    use_wandb=False \
    seed=100 \
    exp_prefix=BC \
    device=cuda:0
```

## Acknowledgments
This work was supported by the United Kingdom Research and Innovation (grant EP/S023208/1), EPSRC Centre for Doctoral Training in Robotics and Autonomous Systems (RAS). Funding for DD was provided by the Edinburgh Laboratory for Integrated Artificial Intelligence - EPSRC (EP/W002876/1).

## Citation
Consider giving as a :star: to reveive notifications. Also, if you found the paper useful for your research, consider citing the paper. Finally, consider citing the following works that made ours possible:  [For Pre-Trained Vision Models in Motor Control, Not All Policy Learning Methods are Created Equal](https://arxiv.org/abs/2304.04591v2), [R3M: A Universal Visual Representation for Robot Manipulation](https://arxiv.org/abs/2203.12601), [The Unsurprising Effectiveness of Pre-Trained Vision Models for Control](https://arxiv.org/abs/2203.03580).
```latex
@article{tsagkas2025pretrainedvisualrepresentationsfall,
    title={When Pre-trained Visual Representations Fall Short: Limitations in Visuo-Motor Robot Learning},
    author={Tsagkas, Nikolaos and Sochopoulos, Andreas and Danier, Duolikun and Vijayakumar, Sethu and Xiaoxuan Lu, Chris and Mac Aodha, Oisin},
    journal={arXiv preprint arXiv:2502.03270},
    year={2025},
}
