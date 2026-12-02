# QShield: Coherence-Blind Circuits and the Adversarial Robustness of Hybrid Quantum–Classical Networks

> **Formerly titled:** *QShield: Securing Neural Networks Against Adversarial Attacks using Quantum Circuits*

[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Paper-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/scholar_lookup?arxiv_id=2604.10933)
[![arXiv](https://img.shields.io/badge/arXiv-2604.10933-b31b1b.svg)](https://arxiv.org/abs/2604.10933)
[![Paper Authors](https://img.shields.io/badge/Paper%20Authors-Azimi%20%7C%20Prakash%20%7C%20Wang%20%7C%20Xiong-0d1117?style=flat&logo=readthedocs&logoColor=white)]()
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](#)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter%20Notebook-F37626?logo=jupyter&logoColor=white)](#)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20MacOS%20%7C%20Windows-lightgrey.svg)](#)
[![No Maintenance Intended](https://img.shields.io/badge/Status-Maintained-green.svg)](#)
[![Media Coverage - Machine Brief](https://img.shields.io/badge/Media%20Coverage-Machine%20Brief-2a9d8f?logo=google-news&logoColor=white)](https://www.machinebrief.com/news/quantum-meets-classical-a-new-shield-against-adversarial-att-nw4y)
[![Media Coverage - Quantum Zeitgeist](https://img.shields.io/badge/Media%20Coverage-Quantum%20Zeitgeist-2a9d8f?logo=google-news&logoColor=white)](https://quantumzeitgeist.com/quantum-circuits-adversarial-defence/)


## 📚 Table of Contents

1. [📋 Overview](#-overview)
2. [🔍 The QShield Framework](#-the-qshield-framework)
3. [💡 QShield-Net: Key Features](#-qshield-net-key-features)
4. [🏗️ Architecture & Components](#%EF%B8%8F-architecture--components)
5. [⚛️ Quantum Circuits](#%EF%B8%8F-quantum-circuits)
6. [🛢️ Datasets](#%EF%B8%8F-datasets)
7. [🧠 Models](#-models)
8. [⚙️ Installation & Setup](#%EF%B8%8F-installation--setup)
9. [🔬 Reproducing the Paper's Results](#-reproducing-the-papers-results)
10. [🌐 Flask Web Application](#-flask-web-application)
11. [🗂️ Code Structure](#%EF%B8%8F-code-structure)
12. [📦 Libraries & Dependencies](#-libraries--dependencies)
13. [📑 Citation](#-citation)
14. [📜 License](#-license)



## 📋 Overview

Hybrid quantum-classical neural networks are often reported to be more robust to adversarial examples than classical networks, yet these claims are rarely tested against adapted attacks, and the source of the robustness is rarely identified. We introduce QShield, an analysis-guided framework for auditing such claims. QShield first establishes exactly what the quantum component computes, then uses this to derive adaptive attacks and matched classical controls, attribute any surviving gain to its source, compare it with adversarial training, and test the resulting design lessons in pre-specified experiments. At its core is a criterion that identifies when an entangling circuit produces classical measurement statistics. We apply QShield to two hybrid designs. The first, QShield-Net, adds a noise-aware quantum branch to a ResNet-18 and has a lower attack success rate than an identically initialized baseline CNN in 94 of 96 comparisons under standard attacks. QShield shows that part of this advantage is an evaluation artifact. Under 30 adaptive attacks, the advantage shrinks but persists, with worst-case robust accuracy 2.7 to 7.2 percentage points above the baseline on average. This gain stems from the Gaussian input noise, not from the classically simulable quantum circuit: a CNN trained with the same noise is equally robust. The second design, a trainable re-uploading quantum head, lies outside the simulable family. Here, QShield rules out gradient masking and shows that training leaves the head's contribution near zero, a failure mode that robust accuracy alone would not reveal. These results yield design principles and a practical guidelines for evaluating robustness claims about hybrid models.

⚠️ In the code, the hybrid model is called QNN (`qnn_model`, `qnn_toolkit.py`). QNN and QShield-Net refer to the same model.



## 🔍 The QShield Framework

A QShield audit compares a hybrid model with a matched classical reference that has the same backbone, initialization, and training procedure. It combines six components:

| Component | Question |
|---|---|
| **Benchmark evaluation** | Does the hybrid model appear more robust under library-default attacks? |
| **Exact analysis** | What does the quantum component compute: classical statistics, input dependence, randomness, gradient path, class bias? |
| **Adaptive evaluation** | Does the advantage survive attacks that meet the requirements derived from the analysis? |
| **Attribution** | Which component produces the surviving gain? (inference-time ablations and classical controls retrained over several seeds) |
| **Calibration** | How large is the gain relative to an established defense, across budgets? |
| **Redesign** | Do the design implications hold when acted on? (pre-specified experiments) |

The implementation of the audit, and instructions for reproducing every result of the paper, are in [`supplementary_material/`](supplementary_material/README.md).



## 💡 QShield-Net: Key Features

* **Modular Hybrid Architecture**: A ResNet-18 backbone whose class logits feed a compact quantum circuit through a forward hook, so the branch can be attached to any classifier.
* **Configurable Quantum Branch**: Enhanced RX/RY/RZ angle encoding through a random orthogonal projection, with selectable entanglement topology (none, linear, star, or full) and circuit depth.
* **Noise Modeling**: Simulation of quantum noise channels (depolarizing, amplitude damping, phase damping, and a mixture of the three), with optional Gaussian input-noise injection.
* **Adaptive Hybrid Fusion**: An MLP computes a per-input fusion weight that combines the classical and quantum class distributions in amplitude space.
* **Benchmark Evaluation**: Eight adversarial attacks (FGSM, PGD, APGD, VMI-FGSM, C&W, DeepFool, One-Pixel, and Square) on MNIST, OrganAMNIST, and CIFAR-10, with DNN and CNN baselines.
* **Device-Aware Training**: Automatic CUDA/CPU device placement for training and evaluation.
* **Jupyter Notebook Integration**: Ready-to-run training and evaluation pipelines with logging, dataset selection, and attack configuration.



## 🏗️ Architecture & Components

<p align="center">
  <img src="/img/_DNN.png" alt="Fully connected DNN architectures for MNIST, OrganAMNIST, and CIFAR-10 datasets" width="500">
  <br>
  Figure 1. Fully connected DNN baselines for MNIST, OrganAMNIST, and CIFAR-10
</p>

<br>

<p align="center">
  <img src="/img/_CNN.png" alt="CNN architectures based on the ResNet-18 backbone for MNIST, OrganAMNIST, and CIFAR-10 datasets" width="500">
  <br>
  Figure 2. CNN baselines based on the ResNet-18 backbone for MNIST, OrganAMNIST, and CIFAR-10
</p>

<br>

<p align="center">
  <img src="/img/_QShield.png" alt="Schematic overview of the QShield-Net architecture" width="500">
  <br>
  Figure 3. Schematic overview of the QShield-Net architecture
</p>



## ⚛️ Quantum Circuits

<p align="center">
  <img src="/img/No-Ent.png" alt="No entanglement quantum circuit" width="500">
  <br>
  Figure 4. Quantum circuit without entanglement
</p>

<br>

<p align="center">
  <img src="/img/Linear-Ent.png" alt="Linear entanglement quantum circuit" width="500">
  <br>
  Figure 5. Quantum circuit with linear entanglement
</p>

<br>

<p align="center">
  <img src="/img/Star-Ent.png" alt="Star entanglement quantum circuit" width="500">
  <br>
  Figure 6. Quantum circuit with star entanglement
</p>

<br>

<p align="center">
  <img src="/img/Full-Ent.png" alt="Full entanglement quantum circuit" width="500">
  <br>
  Figure 7. Quantum circuit with full entanglement
</p>



## 🛢️ Datasets

QShield-Net is evaluated on widely used benchmark datasets for general-purpose and medical image classification:

* **📝 [MNIST](https://pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html)**
  Handwritten digit classification dataset containing 70,000 grayscale images (28×28) across 10 classes (digits 0–9).

* **🖼️ [CIFAR-10](https://pytorch.org/vision/main/generated/torchvision.datasets.CIFAR10.html)**
  Natural image dataset with 60,000 color images (32×32) across 10 object classes (airplane, car, cat, dog, etc.).

* **🫀 [OrganAMNIST](https://medmnist.com/)**
  A medical imaging benchmark derived from abdominal CT scans, containing 11 organ classes.

All datasets can also be accessed directly through the following Hugging Face repository:

🔗 [QShield Datasets on Hugging Face](https://huggingface.co/datasets/QShield-hf/Dataset/tree/main)



## 🧠 Models

The trained DNN, CNN, and QShield-Net models evaluated in the paper (the "original models") are available on Hugging Face:

🔗 [QShield Models on Hugging Face](https://huggingface.co/QShield-hf/Model/tree/main)



## ⚙️ Installation & Setup (Benchmark Evaluation)

#### 1. Environment Setup
```bash
#🔹Create a virtual environment (recommended)
python -m venv qshield

#🔹Activate the environment

# On Linux/macOS:
source qshield/bin/activate

# On Windows:
qshield\Scripts\activate

# If using Conda:
conda activate qshield
```
```bash
# Install dependencies
pip install -r requirements.txt
```

```bash
# Download datasets
python datasets.py

# (OR) Download datasets + trained models from Hugging Face
python hf.py
```


#### 2. Parameters Configuration

This section lists the key options and parameters you can configure in the notebook before training and evaluation.


##### Device Selection

```python
global device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```


##### Model & Dataset Settings

```python
# Choose the quantum circuit pattern:
# Options: no_entanglement_ansatz, linear_entanglement_ansatz, full_entanglement_ansatz, star_entanglement_ansatz
global entanglement_type
entanglement_type = 'no_entanglement_ansatz'

# Choose the dataset:
# Options: MNIST, CIFAR10, OrganAMNIST
global dataset_name
dataset_name = 'OrganAMNIST'

# Choose the base neural network:
# Options: CNN-MNIST, DNN-MNIST, CNN-CIFAR10, DNN-CIFAR10, CNN-OrganAMNIST, DNN-OrganAMNIST
global NN_name
NN_name = 'DNN-OrganAMNIST'
```


##### Adversarial Attack Settings

```python
# Adversarial attack method:
# Options: fgsm_attack, pgd_attack, apgd_attack, vnifgsm_attack, vmifgsm_attack,
#          sinifgsm_attack, cw_attack, deepfool_attack, onepixel_attack, square_attack
global adversarial_attack_name
adversarial_attack_name = 'fgsm_attack'
```


##### Training Parameters

```python
# Number of training epochs
global num_epochs
num_epochs = 10

# Number of classes:
# 10 → MNIST / CIFAR10
# 11 → OrganAMNIST
global NUM_CLASSES
NUM_CLASSES = 11
```


##### QShield-Net (QNN) Settings

```python
# Enable / disable QShield-Net model construction
global construct_qnn_model
construct_qnn_model = True

# QShield-Net configuration
qnn_settings = {
    "output_dim": NUM_CLASSES,                       # Number of output classes
    "circuit_depth": 1,                              # Depth of the quantum circuit
    "noise_strength": 0.005,                         # Quantum noise strength (0.0 – 1.0)
    "input_noise_injection": False,                  # Gaussian input noise (sigma = 0.01); the original models use True
    "entanglement_type": 'no_entanglement_ansatz',   # Entanglement topology of the circuit
    "use_dynamic_weights": True,                     # Input-dependent weighting for the hybrid fusion
    "encoding_method": 'enhanced_angle',             # Data encoding method: 'angle' or 'enhanced_angle'
    "noise_model": 'mixed'                           # Noise model: 'depolarizing', 'amplitude_damping',
                                                     #              'phase_damping', or 'mixed'
}
```

ℹ️ The original models of the paper were trained with `input_noise_injection = True`. Set it to `True` to reproduce them.


##### Target Model, Optimizer & Loss

```python
# Select the target model:
# Options: dnn_model, cnn_model, qnn_model
global target_model
target_model = dnn_model

# Optimizer
optimizer = optim.Adam(target_model.parameters())

# Loss function
loss_fn = nn.NLLLoss()
```



## 🔬 Reproducing the Paper's Results

The benchmark evaluation (attack success rates, clean accuracies, and runtimes) is produced by the notebooks in this repository. Its values are collected in [`docs/Results.ipynb`](docs/Results.ipynb).

All other results of the paper are produced by the audit in [`supplementary_material/`](supplementary_material/README.md):

| Folder | Content |
|---|---|
| `theory_checks/` | Numerical checks of the exact analysis |
| `adaptive_evaluation/` | Verification and adaptive evaluation of the original models, and the inference-time attribution |
| `retraining_experiments/` | Retrained models and classical controls, adversarial training and budget sweep, convergence attacks, and the two redesign experiments, with their pre-specified analysis plans |
| `manuscript_figure_data/` | The data plotted in the paper's figures |

Every analysis can be recomputed from the stored results with numpy and scipy alone, without a GPU:

```bash
cd supplementary_material/theory_checks
python verify_quantum_branch.py
python verify_extended_theory.py
cd ../adaptive_evaluation
python paired_analysis.py
python attack_suite_analysis.py
cd ../retraining_experiments
python -m analysis.make_report --plan extended
```

See [`supplementary_material/README.md`](supplementary_material/README.md) for the full list of analyses, the mapping from each result of the paper to its script and stored output, and instructions for re-running the experiments.



## 🌐 Flask Web Application

```bash
# Download all required datasets
python datasets.py
```

```bash
# Launch the Flask web application
python app.py
```
```bash
# (Optional) Generate additional clean sample images
#    → Edit N_PER_CLASS in images.py, then run:
python images.py
```
```bash
# (Optional) Generate adversarial examples
#    → Open images_adversarial.py and set:
#       ADVERSARIAL_ATTACK_NAME = 'onepixel_attack'   # Options: fgsm_attack, pgd_attack, apgd_attack, vmifgsm_attack,
#                                                     #          cw_attack, deepfool_attack, onepixel_attack, square_attack
#       MODEL_TYPE = 'dnn'                            # Options: cnn, dnn, qnn
#       N_PER_CLASS = 3                               # Images per class to save
#    → Then run:
python images_adversarial.py
```


<table align="center" cellspacing="8" cellpadding="4">
  <tr>
    <td><img src="/img/app/1.png" width="200"></td>
    <td><img src="/img/app/2.png" width="200"></td>
    <td><img src="/img/app/3.png" width="200"></td>
    <td><img src="/img/app/4.png" width="200"></td>
  </tr>
  <tr>
    <td><img src="/img/app/5.png" width="200"></td>
    <td><img src="/img/app/6.png" width="200"></td>
    <td><img src="/img/app/7.png" width="200"></td>
    <td><img src="/img/app/8.png" width="200"></td>
  </tr>
</table>



You can select different trained QShield-Net models by editing the .pt file paths in the LOAD ALL MODELS section of app.py:

```python
# ==========================================================================================
# LOAD ALL MODELS
# ==========================================================================================

models_dict = {
    'mnist': {
        'cnn': load_model('clean_models/clean_model-MNIST-cnn_model.pt', CNN_Grayscale, num_classes=10),
        'dnn': load_model('clean_models/clean_model-MNIST-dnn_model.pt', DNN_Grayscale, num_classes=10),
        'qnn': load_qnn_model('clean_models/clean_model-MNIST-qnn_model-full_entanglement_ansatz.pt')
    },
    'organmnist': {
        'cnn': load_model('clean_models/clean_model-OrganAMNIST-cnn_model.pt', CNN_Grayscale, num_classes=11),
        'dnn': load_model('clean_models/clean_model-OrganAMNIST-dnn_model.pt', DNN_Grayscale, num_classes=11),
        'qnn': load_qnn_model('clean_models/clean_model-OrganAMNIST-qnn_model-full_entanglement_ansatz.pt')
    },
    'cifar10': {
        'cnn': load_model('clean_models/clean_model-CIFAR10-cnn_model.pt', CNN_CIFAR10, num_classes=10),
        'dnn': load_model('clean_models/clean_model-CIFAR10-dnn_model.pt', DNN_CIFAR10, num_classes=10),
        'qnn': load_qnn_model('clean_models/clean_model-CIFAR10-qnn_model-full_entanglement_ansatz.pt')
    }
}
```



## 🗂️ Code Structure

```bash
📁 QShield/
├── 🧠 clean_models/                                             # Trained models (downloaded from Hugging Face)
│   └── clean_model-<dataset>-<model_type>.pt
│   └── ...
├── 🛢️ data/                                                     # Datasets
│   └── CIFAR10/
│   └── MNIST/
│   └── OrganAMNIST/
├── 📚 docs/                                                     # Documentation
│   └── Adversarial Attack Parameters.md
│   └── Dataset Visualization.ipynb
│   └── Results.ipynb                                            # Values of the benchmark evaluation
├── ➕ etc/                                                      # Integrated Jupyter Notebooks
│   └── Jupyter Notebook - Adversarial Attacks.ipynb
│   └── Jupyter Notebook - Model Training & Evaluation.ipynb
├── 🖼️ img/                                                      # Figures, diagrams, and images
│   └── _DNN.png
│   └── _CNN.png
│   └── _QShield.png
│   └── ...
├── 🔬 supplementary_material/                                   # The QShield audit: code, plans, and results of the paper
│   └── README.md
│   └── theory_checks/
│   └── adaptive_evaluation/
│   └── retraining_experiments/
│   └── manuscript_figure_data/
├── 📃 templates/                                                # HTML structure for the web app
│   └── index.html
├── 🌐 app.py                                                    # Flask web app for image classification using preloaded models
├── 🗃️ datasets.py                                               # Download datasets into local ./data folders
├── ⬇️ hf.py                                                     # Download datasets and trained models from Hugging Face
├── 🌄 images.py                                                 # Save sample images from datasets into class-specific folders
├── 🌄 images_adversarial.py                                     # Generate adversarial examples, saving original and perturbed images per class
├── 📓 Jupyter Notebook.ipynb                                    # Primary Jupyter Notebook
├── 📄 LICENSE                                                   # License
├── 🌀 noise_transforms.py                                       # Optional noise transforms
├── ⚛️ qnn_toolkit.py                                            # QShield-Net (QNN) implementation
├── 📖 README.md                                                 # Primary documentation
└── 📦 requirements.txt                                          # Project dependencies
```



## 📦 Libraries & Dependencies

|  Package |  Purpose |
|---------|---------|
| `🔥 torch` | Core deep learning framework (GPU-enabled, PyTorch 2.5.1 + CUDA 12.1) |
| `🖼️ torchvision` | Computer vision utilities, datasets, and transforms |
| `📊 matplotlib` | Visualization and plotting of results |
| `📦 medmnist` | Access to MedMNIST benchmark medical image datasets |
| `🔢 numpy` | Fundamental numerical computing library |
| `📐 scipy` | Scientific computing and statistics |
| `🖌 pillow` | Image processing (loading, saving, and transforming images) |
| `🎯 scikit-learn` | Machine learning utilities for metrics, preprocessing, and models |
| `⏳ tqdm` | Progress bars for loops and training |
| `🖥 psutil` | System and resource monitoring (CPU/GPU/memory usage) |
| `🛡️ torchattacks` | PyTorch-based adversarial attack implementations |
| `🛡️ adversarial-robustness-toolbox` | Adversarial attacks and defenses (ART) |
| `⚛️ pennylane` | Quantum machine learning and hybrid quantum–classical circuits |
| `📋 tabulate` | Pretty-print tabular results |
| `⚙️ pip / setuptools / wheel` | Python packaging and dependency management |
| `🌐 Flask` | Lightweight web framework for building APIs and web apps |
| `🤗 huggingface_hub` | Download and manage models and datasets from Hugging Face |

The audit in `supplementary_material/` lists its own pinned requirements in [`supplementary_material/requirements.txt`](supplementary_material/requirements.txt).



## 📑 Citation

The paper associated with this work is available at the links below:

[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Paper-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/scholar_lookup?arxiv_id=2604.10933)
[![arXiv](https://img.shields.io/badge/arXiv-2604.10933-b31b1b.svg)](https://arxiv.org/abs/2604.10933)

If this repository or the paper has contributed to your research, please acknowledge our work by citing it:

[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Cite-34A853?logo=googlescholar&logoColor=white)](https://scholar.google.com/scholar_lookup?arxiv_id=2604.10933#d=gs_cit&t=1776339950469&u=%2Fscholar%3Fq%3Dinfo%3AdCyx-C3p71cJ%3Ascholar.google.com%2F%26output%3Dcite%26scirp%3D0%26hl%3Den)

```
@article{azimi2026qshield,
  title={QShield: Securing Neural Networks Against Adversarial Attacks using Quantum Circuits},
  author={Azimi, Navid and Prakash, Aditya and Wang, Yao and Xiong, Li},
  journal={arXiv preprint arXiv:2604.10933},
  year={2026}
}
```



## 📜 License

This software is licensed under the GNU General Public License v3.0 (GPLv3). You are free to use, modify, and distribute this software for both personal and commercial purposes, as long as you comply with the terms of the GPLv3 license. This includes preserving the license notice and making the source code of any derivative works available under the same license.
