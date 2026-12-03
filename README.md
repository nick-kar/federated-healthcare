# Privacy-Preserving Federated Learning for Healthcare

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C)
![Flower](https://img.shields.io/badge/Flower-1.13.1-green)
![Opacus](https://img.shields.io/badge/Opacus-1.5.2-blue)
![TenSEAL](https://img.shields.io/badge/TenSEAL-0.3.16-orange)
![Tests](https://img.shields.io/badge/Tests-6%20passed-brightgreen)
![Docker](https://img.shields.io/badge/Docker-Build%20Passing-brightgreen)
![CI](https://github.com/nick-kar/federated-healthcare/actions/workflows/ci.yml/badge.svg)

## Overview

A research-oriented machine learning framework investigating federated learning, differential privacy and homomorphic encryption for healthcare applications.

The project simulates collaborative breast cancer malignancy classification across five healthcare institutions without directly exchanging individual patient records during federated training.

It evaluates the predictive performance, privacy–utility trade-offs and communication requirements of centralized and federated machine learning under homogeneous and heterogeneous data distributions.

The implementation combines PyTorch, Flower, Opacus and TenSEAL with reproducible experiments, automated testing, Docker configuration and GitHub Actions continuous integration.

**This project is a research portfolio prototype, not a clinically validated or production-deployed healthcare system.**

## Key Features

- Centralized neural network classification baseline.
- Federated Averaging (FedAvg) across five simulated healthcare institutions.
- IID and non-IID data partitioning.
- Sample-weighted model parameter aggregation.
- Verification against Flower's FedAvg aggregation implementation.
- Differentially private stochastic gradient descent (DP-SGD).
- Per-client privacy accounting using Opacus.
- Privacy–utility benchmarking across multiple noise multipliers.
- CKKS homomorphic encryption feasibility analysis using TenSEAL.
- Communication payload and computational performance benchmarking.
- Multi-seed reproducibility experiments.
- Automated unit and integration tests.
- Docker configuration and GitHub Actions CI workflow.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Neural network training and inference |
| Flower | Federated model aggregation |
| Opacus | Differential privacy and privacy accounting |
| TenSEAL | CKKS homomorphic encryption |
| NumPy | Numerical operations and parameter aggregation |
| scikit-learn | Dataset, preprocessing and evaluation metrics |
| Matplotlib | Scientific visualizations |
| pytest | Automated testing |
| Docker | Containerization configuration |
| GitHub Actions | Continuous integration |

## Dataset

The project uses the publicly available Wisconsin Diagnostic Breast Cancer dataset, distributed through scikit-learn.

| Property | Description |
|---|---|
| Samples | 569 |
| Input features | 30 numerical features |
| Task | Binary classification |
| Positive class | Malignant |
| Negative class | Benign |
| Training samples | 426 |
| Test samples | 143 |
| Data split | Stratified 75/25 |
| Simulated institutions | 5 |

The dataset contains numerical characteristics derived from digitized images of fine needle aspirates of breast masses.

Feature standardization is fitted exclusively on the pooled training data to prevent test-set leakage.

Pooled standardization is a simulation convenience and is not privacy-preserving preprocessing.

No external dataset download is required.

## System Architecture

```mermaid
flowchart TD
    A[Public Healthcare Dataset] --> B[Stratified Train-Test Split]
    B --> C[Training Data Preprocessing]
    B --> T[Held-Out Test Set]

    C --> D[Centralized Baseline]
    C --> E[IID / Non-IID Partitioning]

    E --> H1[Hospital 1]
    E --> H2[Hospital 2]
    E --> H3[Hospital 3]
    E --> H4[Hospital 4]
    E --> H5[Hospital 5]

    H1 <--> S[Global Model and FedAvg]
    H2 <--> S
    H3 <--> S
    H4 <--> S
    H5 <--> S

    S --> F[Federated Global Model]
    D --> V[Performance Evaluation]
    F --> V
    T --> V

    V --> R[Metrics and Benchmark Results]
```

Each simulated hospital trains a local neural network using its assigned records.

The global model is distributed to all participating clients at the beginning of each communication round. After local training, the updated model parameters are aggregated using sample-weighted Federated Averaging.

The hospitals are simulated sequentially within a single Python process. Flower is used for aggregation verification rather than distributed client-server orchestration.

Differential privacy is applied during local training in the DP configuration. Homomorphic encryption is evaluated through a separate feasibility experiment.

## Machine Learning Model

The classification model is a multilayer perceptron implemented in PyTorch.

| Component | Configuration |
|---|---|
| Input layer | 30 features |
| Hidden layer | 16 neurons |
| Hidden activation | ReLU |
| Output layer | 1 logit |
| Trainable parameters | 513 |
| Loss function | BCEWithLogitsLoss |
| Optimizer | Stochastic Gradient Descent |
| Learning rate | 0.08 |
| Batch size | 16 |
| Communication rounds | 20 |
| Local epochs per round | 2 |
| Random seeds | 42, 43, 44 |

The centralized baseline uses the same model architecture and number of epoch blocks. However, the number of optimizer steps is not necessarily identical to that of federated training.

## Federated Learning Methodology

### Federated Averaging

The global model is updated using sample-weighted aggregation:

$$
w^{(t+1)} =
\sum_{k=1}^{K}
\frac{n_k}{\sum_{j=1}^{K} n_j}
w_k^{(t+1)}
$$

where:

- $K$ is the number of participating clients.
- $n_k$ is the number of training samples assigned to client $k$.
- $w_k^{(t+1)}$ represents the locally updated model parameters.
- $w^{(t+1)}$ represents the aggregated global model.

All five clients participate in each communication round.

Two aggregation implementations are evaluated:

1. A custom NumPy implementation of sample-weighted FedAvg.
2. Flower's FedAvg aggregation helper.

The automated tests verify numerical agreement between the two implementations.

### IID and Non-IID Data Distributions

Two data partitioning strategies are investigated:

- **IID:** Random partitioning designed to approximate homogeneous client distributions.
- **Non-IID:** Label-dependent partitioning designed to simulate heterogeneous disease prevalence across institutions.

The non-IID configuration produces the following client distributions:

| Simulated hospital | Training samples | Malignancy prevalence |
|---|---:|---:|
| Hospital 1 | 99 | 10.10% |
| Hospital 2 | 92 | 22.83% |
| Hospital 3 | 85 | 37.65% |
| Hospital 4 | 79 | 54.43% |
| Hospital 5 | 71 | 74.65% |
| **Total** | **426** | — |

This configuration represents a controlled label-distribution shift rather than independently collected hospital datasets.

## Differential Privacy

Differentially private training is implemented using Opacus and DP-SGD.

The mechanism combines:

- Per-sample gradient computation.
- Gradient norm clipping.
- Gaussian noise injection.
- Privacy accounting across training steps.

The clipped gradient for an individual sample is:

$$
\bar{g}_i =
\frac{g_i}
{\max(1,\lVert g_i\rVert_2/C)}
$$

A simplified representation of the noisy aggregated gradient is:

$$
\tilde{g} =
\frac{1}{B}
\left(
\sum_{i=1}^{B}\bar{g}_i
+
\mathcal{N}(0,\sigma^2 C^2 I)
\right)
$$

where:

- $C$ is the gradient clipping threshold.
- $\sigma$ is the noise multiplier.
- $B$ represents the batch-size normalization in the simplified formulation.
- $\mathcal{N}$ represents Gaussian noise.

The actual implementation uses Opacus-managed sampling, gradient processing and privacy accounting.

### Privacy Configuration

| Parameter | Value |
|---|---|
| Gradient clipping norm | 1.0 |
| Noise multipliers | 0.8, 1.2, 2.0 |
| Privacy accountant | Rényi Differential Privacy (RDP) |
| Delta | 1e-5 |
| Privacy granularity | Record-level, per client |
| Accountant persistence | Across communication rounds |

A lower epsilon represents a stronger reported privacy bound for a fixed delta under the same accounting assumptions.

The reported privacy budgets are conditional on fixed preprocessing and client partitions. They do not establish end-to-end differential privacy for the entire pipeline.

## Experimental Design

Five principal configurations are benchmarked:

| Configuration | Description |
|---|---|
| Centralized | Training on pooled training data |
| IID FedAvg | Federated training with random client partitions |
| Non-IID FedAvg | Federated training with heterogeneous client distributions |
| Flower FedAvg | Non-IID training using Flower aggregation |
| DP-FedAvg | Non-IID federated training with Opacus DP-SGD |

All principal experiments use three random seeds, 20 communication rounds and two local epochs per round.

Additional experiments evaluate the effect of different differential privacy noise multipliers.

## Experimental Results

### Predictive Performance

Mean held-out test performance across three random seeds:

| Configuration | ROC-AUC | F1-score | Accuracy |
|---|---:|---:|---:|
| Centralized | 0.9945 | 0.9641 | 97.44% |
| IID FedAvg | 0.9941 | 0.9677 | 97.67% |
| Non-IID FedAvg | 0.9938 | 0.9645 | 97.44% |
| Flower FedAvg | 0.9938 | 0.9645 | 97.44% |
| DP-FedAvg (noise = 1.2) | 0.9918 | 0.9505 | 96.50% |

### Model Convergence

![Federated Learning Benchmark](results/full.png)

The convergence visualization reports mean ROC-AUC across random seeds.

The shaded bands represent the minimum and maximum observed values across seeds, not statistical confidence intervals.

### Principal Findings

- Non-IID federated learning achieved a ROC-AUC of 0.9938 and accuracy of 97.44%.
- Federated learning maintained predictive performance close to the centralized baseline on this dataset.
- Flower aggregation reproduced the predictive metrics of the custom FedAvg implementation.
- Differentially private training maintained high predictive utility across the investigated configurations.

These findings are descriptive experimental observations and do not establish statistical equivalence or clinical effectiveness.

## Privacy–Utility Benchmark

Three differential privacy noise multipliers were evaluated to investigate the relationship between privacy accounting and predictive performance.

| Noise multiplier | ROC-AUC | F1-score | Accuracy | Minimum epsilon | Maximum epsilon |
|---|---:|---:|---:|---:|---:|
| 0.8 | 0.9920 | 0.9505 | 96.50% | 29.94 | 35.46 |
| 1.2 | 0.9918 | 0.9505 | 96.50% | 14.14 | 17.16 |
| 2.0 | 0.9920 | 0.9474 | 96.27% | 6.58 | 8.01 |

All privacy budgets use delta = 1e-5.

Increasing the noise multiplier from 0.8 to 2.0 resulted in:

- Approximately **77.4% reduction in maximum reported epsilon**.
- Approximately **0.23 percentage-point reduction in accuracy**.
- Practically unchanged mean ROC-AUC at the reported precision.

### Per-Client Privacy Accounting

| Simulated hospital | Noise 0.8 | Noise 1.2 | Noise 2.0 |
|---|---:|---:|---:|
| Hospital 1 | 29.94 | 14.14 | 6.58 |
| Hospital 2 | 32.43 | 15.46 | 7.20 |
| Hospital 3 | 32.43 | 15.46 | 7.20 |
| Hospital 4 | 35.46 | 17.16 | 8.01 |
| Hospital 5 | 35.46 | 17.16 | 8.01 |

The noise multiplier of 2.0 represents a favorable observed privacy–utility trade-off among the tested configurations.

However, this observation is based on a small public dataset and three random seeds. It should not be interpreted as a universally optimal privacy configuration.

The reported epsilon values also do not establish that the privacy protection is sufficient for sensitive clinical deployment.

## Homomorphic Encryption

A standalone homomorphic encryption experiment investigates the feasibility of encrypted weighted model aggregation using TenSEAL and the CKKS scheme.

CKKS supports approximate arithmetic on encrypted numerical values.

The experiment evaluates synthetic parameter vectors with the same dimensionality as the neural network model.

### Encryption Workflow

```mermaid
flowchart LR
    A[Local Parameter Vectors] --> B[CKKS Encryption]
    B --> C[Encrypted Parameter Vectors]
    C --> D[Encrypted Weighted Aggregation]
    D --> E[Encrypted Global Vector]
    E --> F[Decryption with Secret Context]
    F --> G[Decrypted Global Vector]
    A --> H[Plaintext Weighted Aggregation]
    H --> I[Numerical Error Evaluation]
    G --> I
```

The aggregation operation uses a public encryption context without the secret decryption key.

A separate secret context decrypts the resulting aggregate.

### CKKS Configuration

| Parameter | Value |
|---|---|
| Polynomial modulus degree | 8192 |
| Coefficient modulus bit sizes | 60, 40, 40, 60 |
| Global scale | 2^40 |
| Number of parameter vectors | 5 |
| Vector dimensionality | 513 |

### Encryption Benchmark

| Metric | Measured result |
|---|---:|
| Maximum absolute numerical error | 2.06e-7 |
| Execution time | 42.80 ms |
| Plaintext upload payload | 20,520 bytes |
| Encrypted upload payload | 1,672,219 bytes |
| Communication overhead | 81.49x |

The experiment demonstrates that encrypted weighted aggregation can reproduce plaintext aggregation with a very small numerical approximation error.

However, ciphertext serialization substantially increases communication requirements.

This is a standalone feasibility experiment. Homomorphic encryption is not integrated into the federated training loop, and threshold decryption is not implemented.

The secret-key holder could decrypt individual ciphertexts if given access to them.

## Communication Efficiency

The neural network contains 513 trainable parameters.

For standard federated training using float32 parameters, the estimated communication payload is:

$$
V = 513 \times 4 \times 5 \times 2 \times 20
$$

$$
V = 410400 \text{ bytes}
$$

| Parameter | Value |
|---|---:|
| Model parameters | 513 |
| Bytes per float32 parameter | 4 |
| Participating clients | 5 |
| Communication directions | 2 |
| Communication rounds | 20 |
| Total estimated parameter payload | 410,400 bytes |

This estimate includes model parameter uploads and downloads but excludes protocol metadata, serialization overhead and network transport costs.

The homomorphic encryption benchmark uses a separate synthetic-vector representation. Its payload measurements should not be directly interpreted as the total encrypted communication cost of a complete federated training run.

Reported execution times represent sequential local wall-clock measurements, not real distributed network latency.

## Repository Structure

```text
federated-healthcare/
├── .github/
│   └── workflows/
│       └── ci.yml
├── results/
│   ├── benchmark.json
│   ├── benchmark.png
│   ├── full.json
│   ├── full.png
│   ├── dp_noise_08.json
│   ├── dp_noise_20.json
│   ├── encryption.json
│   ├── run.log
│   └── tests.txt
├── tests/
│   └── test_core.py
├── experiment.py
├── encryption.py
├── plot.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

### Main Components

| File | Description |
|---|---|
| experiment.py | Data preparation, model training, FedAvg, DP-SGD and benchmarking |
| encryption.py | CKKS encrypted aggregation feasibility experiment |
| plot.py | Model convergence visualization |
| test_core.py | Automated numerical and integration tests |
| requirements.txt | Pinned Python dependencies |
| Dockerfile | Containerized execution configuration |
| ci.yml | Automated testing and Docker build workflow |
| results/ | Experimental outputs and scientific visualizations |

## Installation

### Prerequisites

- Python 3.12
- Git
- Internet connection for dependency installation
- Docker (optional)

A GPU is not required.

### Windows PowerShell

Clone the repository:

```powershell
git clone https://github.com/nick-kar/federated-healthcare.git
cd federated-healthcare
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install CPU-compatible PyTorch:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```powershell
python -m pip check
```

### Verified Local Environment

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.12.10 |
| PyTorch | 2.5.1+cpu |
| Flower | 1.13.1 |
| Opacus | 1.5.2 |
| TenSEAL | 0.3.16 |
| NumPy | 1.26.4 |
| scikit-learn | 1.5.2 |

## Reproducing the Experiments

### Full Benchmark

```powershell
python experiment.py --modes central iid non-iid flower dp --output results/full.json
```

### Generate Convergence Visualization

```powershell
python plot.py results/full.json
```

### Differential Privacy Noise Sweep

```powershell
python experiment.py --modes dp --noise 0.8 --output results/dp_noise_08.json
```

```powershell
python experiment.py --modes dp --noise 1.2 --output results/dp_noise_12.json
```

```powershell
python experiment.py --modes dp --noise 2.0 --output results/dp_noise_20.json
```

The principal benchmark already includes the noise multiplier of 1.2. The separate command is provided for independent reproduction.

### Homomorphic Encryption Benchmark

```powershell
python encryption.py
```

To save the results as UTF-8 JSON:

```powershell
python encryption.py | Set-Content -Encoding UTF8 results/encryption.json
```

### Quick Smoke Experiment

```powershell
python experiment.py --modes central iid non-iid flower dp --seeds 42 --rounds 2 --output results/smoke.json
```

Experimental execution times and encrypted payload sizes may vary across machines and executions.

## Automated Testing

Execute the complete test suite:

```powershell
python -m pytest -q
```

The test suite covers:

- Sample-weighted aggregation correctness.
- Client partition integrity.
- Federated training execution.
- Flower aggregation equivalence.
- Opacus differential privacy execution and accounting.
- Homomorphic encryption numerical correctness.

### Verified Test Results

```text
6 passed, 3 warnings in 5.93s
```

All six tests passed on the verified Windows environment without failures or skipped tests.

The warnings concern disabled secure random number generation in Opacus and deprecated PyTorch backward-hook behavior.

Secure randomness is disabled for experimentation. A production implementation would require appropriate cryptographically secure randomness and additional validation.

## Docker

A Dockerfile is provided to support reproducible containerized execution.

Build the image:

```bash
docker build -t federated-healthcare .
```

Run the containerized test suite:

```bash
docker run --rm federated-healthcare
```

Local verification was performed using Python 3.12 on Windows. The Docker image was successfully built through GitHub Actions in a Linux environment.

## Continuous Integration

A GitHub Actions workflow is provided in:

```text
.github/workflows/ci.yml
```

The workflow is configured to perform:

1. Python environment setup.
2. Dependency installation.
3. Automated test execution.
4. Federated learning smoke experiments.
5. Homomorphic encryption verification.
6. Docker image build.

All GitHub Actions workflow steps passed successfully, including dependency installation, automated testing, federated learning smoke experiments, homomorphic encryption verification and Docker image building.

## Reproducibility

The project supports reproducible experimentation through:

- Explicit random seeds.
- Pinned dependencies.
- Consistent model architecture.
- Controlled experimental configurations.
- Automated tests.
- Saved JSON benchmark results.
- Reproducible visualization scripts.
- Containerization and CI configuration.

The principal experiments use seeds 42, 43 and 44.

Exact runtime and encryption measurements are hardware- and execution-dependent. Deterministic experimental seeds are used for reproducibility rather than production-grade cryptographic randomness.

The initial benchmark artifacts were generated in a separate authoring environment. The full benchmark and advanced privacy experiments were subsequently executed in the verified Windows environment.

## Limitations

This project intentionally uses a controlled research simulation.

Important limitations include:

- The dataset is small and publicly available.
- Simulated hospitals are partitions of a single dataset rather than independent clinical institutions.
- Federated training executes sequentially in one process.
- Flower is used for aggregation rather than full distributed orchestration.
- Pooled feature standardization is not privacy-preserving.
- Label-dependent partitioning is outside the reported privacy guarantee.
- Differential privacy accounting is conditional on the experimental assumptions.
- Secure random number generation is disabled.
- Homomorphic encryption is evaluated separately from model training.
- Threshold decryption and secure key management are not implemented.
- Communication estimates exclude real network and protocol overhead.
- Repeated held-out evaluation is used for descriptive convergence reporting.
- Three random seeds do not establish statistical equivalence.
- No independent clinical validation or regulatory compliance assessment has been performed.

Consequently, the results should not be interpreted as evidence of clinical readiness, GDPR compliance or an end-to-end privacy guarantee.

## Future Work

Potential research and engineering extensions include:

- Distributed Flower client-server deployment.
- Privacy-preserving feature preprocessing.
- Integrated encrypted federated aggregation.
- Secure aggregation and threshold decryption.
- Client-level differential privacy.
- Per-hospital performance and fairness evaluation.
- Client dropout and partial participation.
- Robustness against malicious clients.
- Larger and independently collected healthcare datasets.
- Communication compression and scalability benchmarking.
- Formal threat modeling and secure key management.
- Independent clinical validation.

## Key Achievements

- Implemented and benchmarked federated learning across five simulated healthcare institutions.
- Achieved 0.9938 ROC-AUC and 97.44% accuracy under heterogeneous client distributions.
- Verified custom FedAvg aggregation against Flower.
- Implemented DP-SGD with persistent per-client privacy accounting.
- Reduced maximum reported epsilon by approximately 77.4% while maintaining a ROC-AUC of approximately 0.9920.
- Demonstrated CKKS encrypted aggregation with a maximum numerical error of approximately 2.06e-7.
- Quantified an approximately 81.49x encrypted upload payload overhead.
- Successfully executed all six automated tests.
- Established reproducible experiments with Docker and CI configurations.

## References

1. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS.
   https://proceedings.mlr.press/v54/mcmahan17a.html

2. Abadi, M. et al. (2016). Deep Learning with Differential Privacy. ACM CCS.
   https://arxiv.org/abs/1607.00133

3. Cheon, J. H. et al. (2017). Homomorphic Encryption for Arithmetic of Approximate Numbers. ASIACRYPT.
   https://eprint.iacr.org/2016/421

4. Flower Documentation.
   https://flower.ai/docs/

5. Opacus Documentation.
   https://opacus.ai/

6. TenSEAL.
   https://github.com/OpenMined/TenSEAL

7. PyTorch Documentation.
   https://pytorch.org/docs/stable/

8. Wisconsin Diagnostic Breast Cancer Dataset.
   https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

## Author

**Nikolaos Karkanis, PhD**

Research interests: Machine Learning, Artificial Intelligence, Scientific Computing, Biomedical Engineering and Privacy-Preserving AI.

GitHub: https://github.com/nick-kar

## Project Disclaimer

This is an AI-assisted research portfolio implementation developed for educational and experimental purposes.

It is not intended for medical diagnosis, clinical decision-making or the processing of confidential patient information in a production environment.
