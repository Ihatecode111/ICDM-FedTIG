# FedTIG: Model-Decoupled Federated Topological Alignment for Incomplete Multimodal Fake News Detection

[![Conference](https://img.shields.io/badge/ICDM-2026-blue.svg)](https://wi-lab.com/cyberchair/2026/icdm26/scripts/submit.php)
[![Review](https://img.shields.io/badge/Review-Triple--Blind-red.svg)]()
[![Status](https://img.shields.io/badge/Status-Core_Algorithm_Release-success.svg)]()

This anonymous repository provides the **core algorithmic implementation** and the **federated execution pipeline** for the FedTIG framework. It is released exclusively to facilitate peer review and to verify the mathematical formulations and engineering feasibility presented in our paper.

## ⚠️ Triple-Blind Review & Data Privacy Notice
In strict accordance with the **ICDM Triple-Blind Review Policy** and cross-platform data privacy regulations, the complete end-to-end data loaders, the raw multimodal datasets (Twitter, Weibo, PolitiFact), and the massive pre-trained feature extractors (XLM-RoBERTa, ResNet-50) are purposefully withheld from this repository. 

This precaution guarantees absolute anonymity and prevents any potential data leakage during the review phase. **The fully executable codebase, processed data splits, and pre-trained checkpoints will be open-sourced entirely upon paper acceptance.**

## 1. Repository Structure (Core Contributions)
To demonstrate the exact engineering implementation of our methodology without violating the blind review policy, we have distilled the framework into two core modules:

- `fedtig_core.py`: Contains the complete implementation of the Client and Server architectures.
  - **Module I**: `FactDrivenGenerator` & `CrossModalFactAttention` (Ref: Eq. 2 & Eq. 3)
  - **Module II**: `EvidentialUncertainty` & `EvidentialGIB` for topology purification (Ref: Eq. 4 & Eq. 5)
  - **Module III**: `FedTIGServer` for Wasserstein Barycenter alignment via POT (Ref: Eq. 6)
  - **Alternating Optimization**: Strict parameter decoupling of generative and structural gradients (Ref: Eq. 8 & Eq. 9).
  
- `main_federated.py`: The federated execution engine that orchestrates the Client-Server communication, global optimal transport aggregation, and rigorous performance evaluation.

## 2. Dependencies
We recommend setting up a virtual environment. The core framework relies on the following standard libraries:
- Python >= 3.8
- PyTorch >= 2.0.0
- PyTorch Geometric (PyG)
- POT (Python Optimal Transport) >= 0.9.0
- scikit-learn

## 3. Operational Integrity Verification (How to Run)
While the real-world datasets are omitted, we provide a `DummyDataGenerator` within the execution script. This allows reviewers to dynamically compile the computational graph, verify tensor dimensionalities across the highly complex multimodal-graph modules, and validate the federated communication loop.

You can verify the operational integrity of the FedTIG architecture by running the following command:

```bash
python main_federated.py --num_clients 20 --global_rounds 50 --local_epochs 5 --masking_rate 0.3
