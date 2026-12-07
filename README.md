# Deep Learning Experiments

A collection of four academic machine learning experiments implemented in Python and PyTorch using Jupyter/Google Colab notebooks. The notebooks retain the original code, saved outputs, figures and conclusions.

## Experiments

| Notebook | Topic | Approach |
| --- | --- | --- |
| [01 – CNN and MLP gradient analysis](01_cnn_mlp_gradient_analysis.ipynb) | MNIST classification | Compare CNN and MLP training, gradient norms and gradient distributions across layers and epochs. |
| [02 – Adversarial training](02_adversarial_training.ipynb) | CIFAR-10 robustness | Compare standard and adversarially trained CNNs under transferred FGSM attacks. |
| [03 – Adversarial perturbations](03_adversarial_perturbations.ipynb) | Wine classification | Compare random noise and FGSM perturbations against an MLP using standardized features. |
| [04 – Multi-task attention](04_multitask_attention.ipynb) | Synthetic sequences | Use attention to predict the maximum value and classify whether a sequence is sorted; visualize attention heads. |

## Selected findings

- **Gradient analysis:** Both architectures exhibit changing gradient distributions across training; the CNN shows a more pronounced reduction in gradient norms after the initial epoch.
- **Adversarial training:** At FGSM epsilon 0.05, transferred-attack accuracy was 27.43% for the adversarially trained model versus 20.32% for the standard model, with a slight reduction in clean accuracy (54.57% versus 56.55%).
- **Perturbation comparison:** At epsilon 1.0, Wine classification accuracy was 88.89% under random noise and 5.56% under FGSM.
- **Multi-task attention:** Attention visualizations suggest different patterns for maximum-value prediction and sortedness classification. The notebook evaluates on training data, so its metrics do not establish held-out generalization. Attention patterns are descriptive, not proof of causal reasoning.

Results are from the original saved notebook runs, not newly reproduced benchmarks. Results may vary with random initialization and training.

## Running the notebooks

Open any notebook in Google Colab or Jupyter. For a local Python environment, install dependencies:

```bash
pip install -r requirements.txt
jupyter notebook
```

Run cells in order. MNIST and CIFAR-10 are downloaded through torchvision; the Wine dataset is loaded through scikit-learn. A GPU is optional, though training can be slower on CPU.

## Context

Academic coursework experiments. This repository is a learning portfolio rather than a production ML system.
