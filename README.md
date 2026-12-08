# Cross-Modal Graph Alignment With Prototype Bridging for Few-Shot Radar Image Recognition

<div align="right">
  <a href="#english">English</a> | <a href="#chinese">中文</a>
</div>

---

<a name="english"></a>
## English

**Accepted to IEEE Transactions on Circuits and Systems for Video Technology (TCSVT), 2026**

[[IEEE Xplore]](https://ieeexplore.ieee.org/document/11770333) · [[DOI]](https://doi.org/10.1109/TCSVT.2026.3749703)

This repository provides the official implementation of **RAGA-PB**. It transfers class-level HRRP scattering priors into the ISAR prototype space through prototype bridging, improving few-shot radar image recognition at unseen aspect angles.

> Few-shot radar image recognition under aspect extrapolation is a challenging problem in radar image understanding, especially when only a few samples from observed aspect angles are available while recognition is required over unseen aspect ranges. To address this issue, we propose RAGA-PB, a radar graph alignment framework that aligns graph-derived class-level representations across modalities through prototype-level bridging. High-resolution range profile (HRRP) and inverse synthetic aperture radar (ISAR) observations are represented as modality-specific scattering-response graphs and encoded by separate graph encoders. An HRRP Scattering Prototype Bank (HSPB) is constructed from source-domain HRRP samples, while a Linear Prototype Transport (LPT) module maps the resulting HRRP class prototypes into the ISAR prototype space. The transported source prototypes are then fused with target-domain ISAR support prototypes through Shot-Adaptive Prototype Fusion (SAPF), with the source-prior weight adaptively decreasing as the number of ISAR support shots increases. Experiments on a six-class φ-Holdout evaluation setting show that RAGA-PB improves the Graph ProtoNet baseline by +10.25 pp and +6.20 pp in the 1% and 5% 1-shot settings, respectively. The paper further evaluates complexity, prototype transport, robustness, and measured-data generalization.

<p align="center">
  <img src="./assets/raga_pb_overview.png" alt="Overview of RAGA-PB" width="95%">
</p>

### Highlights

- **Modality-specific graph encoding:** HRRP dominant-response graphs and ISAR scattering-center graphs are encoded independently, without encoder-weight sharing.
- **Prototype-level cross-modal transfer:** HSPB stores HRRP class prototypes, LPT transports them into the ISAR prototype space, and SAPF combines the transported priors with few-shot ISAR support prototypes.
- **Shot-adaptive fusion:** SAPF uses $\alpha_K=\alpha_{\max}\tau/(K+\tau)$, so the HRRP-prior contribution decreases as more ISAR support shots become available.
- **Recognition at unseen aspects:** The main evaluation uses a six-class φ-Holdout protocol with disjoint support and query aspect ranges.

### Main Results

Top-1 accuracy (%) reported in **Table II of the paper**:

| Target ISAR training ratio | Setting | Graph ProtoNet | RAGA-PB | Improvement |
|---|---|---:|---:|---:|
| 1% | 1-shot | 71.36 ± 0.92 | **81.61 ± 0.86** | **+10.25 pp** |
| 5% | 1-shot | 82.55 ± 0.75 | **88.75 ± 0.62** | **+6.20 pp** |

The shared-episode evaluation is implemented in `scripts/image_baselines/eval_graph_on_image_episodes.py`.

---

<a name="chinese"></a>
## 中文

**已被 IEEE Transactions on Circuits and Systems for Video Technology（TCSVT）2026 接收**

[[IEEE Xplore]](https://ieeexplore.ieee.org/document/11770333) · [[DOI]](https://doi.org/10.1109/TCSVT.2026.3749703)

本仓库提供 **RAGA-PB** 的官方实现。该方法通过原型桥接，将类别级 HRRP 散射先验映射到 ISAR 原型空间，提升未见方位角条件下的小样本雷达图像识别性能。

> 方位角外推条件下的小样本雷达图像识别是雷达图像理解中的一项难题，尤其是当仅能获取观测方位角范围内的少量样本，而识别任务却需要覆盖未见方位范围时。为此，我们提出 RAGA-PB，一种通过原型级桥接对齐不同模态图派生类别级表示的雷达图对齐框架。高分辨距离像（HRRP）与逆合成孔径雷达（ISAR）观测分别表示为模态特定的散射响应图，并由相互独立的图编码器编码。首先利用源域 HRRP 样本构建 HRRP 散射原型库（HSPB），随后通过线性原型运输（LPT）模块将所得 HRRP 类别原型映射至 ISAR 原型空间。运输后的源域原型再通过支持样本数自适应原型融合（SAPF）与目标域 ISAR 支持原型融合，且随着 ISAR 支持样本数增加，源域先验权重自适应降低。在六类 φ-Holdout 评估设置下，RAGA-PB 在 1% 和 5% 1-shot 设置中分别较 Graph ProtoNet 基线提升 +10.25 和 +6.20 个百分点。论文还报告了复杂度、原型运输、鲁棒性及实测数据泛化实验。

<p align="center">
  <img src="./assets/raga_pb_overview.png" alt="RAGA-PB 方法总览" width="95%">
</p>

### 方法特点

- **模态特定的图编码：** HRRP 主导响应图与 ISAR 散射中心图分别由独立编码器处理，不共享编码器权重。
- **原型级跨模态迁移：** HSPB 存储 HRRP 类别原型，LPT 将其运输到 ISAR 原型空间，SAPF 再融合运输后的先验与小样本 ISAR 支持原型。
- **支持样本数自适应融合：** SAPF 使用 $\alpha_K=\alpha_{\max}\tau/(K+\tau)$，随着 ISAR 支持样本增多，自适应降低 HRRP 先验的贡献。
- **面向未见方位识别：** 主实验采用六类 φ-Holdout 协议，支持集与查询集使用互不重叠的方位角范围。

### 主要结果

以下为论文 **Table II** 报告的 Top-1 准确率（%）：

| 目标 ISAR 训练数据比例 | 设置 | Graph ProtoNet | RAGA-PB | 提升 |
|---|---|---:|---:|---:|
| 1% | 1-shot | 71.36 ± 0.92 | **81.61 ± 0.86** | **+10.25 个百分点** |
| 5% | 1-shot | 82.55 ± 0.75 | **88.75 ± 0.62** | **+6.20 个百分点** |

共享 episode 评估代码位于 `scripts/image_baselines/eval_graph_on_image_episodes.py`。

---

## Repository Layout / 代码结构

```text
RAGA_PB/
├── assets/          # Method figure
├── models/raga/     # Model modules
├── scripts/
│   ├── episodes/    # Episode sampling
│   ├── graphs/      # Graph construction
│   ├── measured/    # Measured-data processing
│   ├── image_baselines/
│   └── eval_complexity.py
├── src/             # Data utilities
├── train/           # Training and evaluation
└── tests/
```

## Platform / 平台

The implementation uses Python, PyTorch, and PyTorch Geometric. Linux and Conda are recommended. For GPU execution, install the PyTorch and PyTorch Geometric builds that match your CUDA version.

本实现基于 Python、PyTorch 和 PyTorch Geometric，推荐使用 Linux 与 Conda。GPU 运行时应选择与 CUDA 版本匹配的安装包。

## Getting Started / 快速开始

```bash
git clone https://github.com/Niuxinyi02/RAGA_PB.git
cd RAGA_PB
conda create -n raga python=3.10 -y
conda activate raga
```

Install the core dependencies. See the [PyTorch](https://pytorch.org/get-started/locally/) and [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) installation guides for platform-specific builds.

```bash
pip install torch torchvision
pip install torch-geometric
pip install numpy pandas scipy scikit-learn pyarrow PyYAML Pillow tqdm
```

### Dataset Structure / 数据集结构

```text
data/
├── simulated/
│   ├── hrrp/                # HRRP .mat files
│   └── isar/                # ISAR images
│       ├── train/<class_name>/
│       └── test/<class_name>/
├── measured/
│   ├── hrrp/                # .npz + dataset_index.json
│   └── isar/                # ISAR .mat files
└── processed/
    ├── raga/
    │   ├── isar_manifest.jsonl
    │   ├── isar_image_index.parquet
    │   └── graphs/
    └── measured/
        ├── hrrp_tokens/
        └── graphs/
```

Prepare the datasets and generated graphs in these directories before running the experiments.

实验前，请在上述目录中准备数据集并生成图文件。

### Main Training and Evaluation / 主实验训练与评估

1. Build scattering-response graphs and train the source HRRP encoder. The training command also constructs the HSPB.

```bash
python scripts/graphs/build_hrrp_graphs.py --full
python scripts/graphs/build_isar_graphs.py --full
python train/pretrain_hrrp_encoder.py --device cuda:0
```

2. Train RAGA-PB across the main ratio and shot settings.

```bash
python train/train_raga_pb_unified.py \
  --ratios 0.01,0.05,0.2,1.0 --shots 1,5 \
  --seeds 0,1,2,3,4 --run-tag paper --device cuda:0
```

3. Build the image index and shared evaluation episodes.

```bash
python scripts/image_baselines/build_isar_image_index.py
python scripts/image_baselines/build_episode_files.py \
  --index data/processed/raga/isar_image_index.parquet \
  --ratios 0.01:1pct 0.05:5pct 0.2:20pct 1.0:100pct \
  --shots 1 5 --seeds 0 1 2 3 4
```

4. Evaluate graph methods on shared episodes. The following example uses the 5% 1-shot setting with seed 0; repeat it for the other settings and seeds.

```bash
python scripts/image_baselines/eval_graph_on_image_episodes.py \
  --episodes outputs/raga_image_baselines_v1/episodes/episodes_r5pct_s1_seed0.parquet \
  --run_dir outputs/raga_pb/runs/r5pct_s1_seed0_paper \
  --ratio r5pct --shot 1 --seed 0 \
  --methods GraphProtoNet-GINE RAGAPB-SAPF LabelShuffle-SAPF \
  --device cuda:0
```

5. Merge locally generated prediction files after completing the required runs.

```bash
python scripts/image_baselines/merge_all_predictions.py
```

Image-level baseline implementations are under `scripts/image_baselines/`. Use `--help` on each runner for its required arguments.

图像基线实现位于 `scripts/image_baselines/`，各运行脚本的参数可通过 `--help` 查看。

### Main-Paper Experiment Coverage / 正文实验入口

- **Table II and data efficiency:** `train_raga_pb_unified.py` and `scripts/image_baselines/`
- **Table III:** `scripts/eval_complexity.py`
- **Table IV:** `train/eval_lpt_transport_ablation.py` and `train/train_encoder_transfer.py`
- **Graph and SNR robustness:** `train/eval_graph_robustness.py` and `train/eval_snr_robustness.py`

Experiment outputs are saved under `outputs/` and `reports/`.

实验输出保存在 `outputs/` 和 `reports/` 目录中。

---

## Citation / 引用

```bibtex
@ARTICLE{11770333,
  author={Chen, Lingfeng and Niu, Xinyi and Hu, Panhe and Zhang, Shuanghui and Liu, Li and Liu, Zhen and Liu, Yongxiang},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  title={Cross-Modal Graph Alignment With Prototype Bridging for Few-Shot Radar Image Recognition},
  year={2026},
  note={Early Access},
  doi={10.1109/TCSVT.2026.3749703},
  url={https://ieeexplore.ieee.org/document/11770333}
}
```

## Contact / 联系方式

**Lingfeng Chen**

National University of Defense Technology / 国防科技大学

[chenlingfeng@nudt.edu.cn](mailto:chenlingfeng@nudt.edu.cn)

[Lingfeng Chen's Homepage / 个人主页](http://lingfengchen.cn/)
