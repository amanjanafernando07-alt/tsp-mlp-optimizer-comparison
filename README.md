# Travelling Salesperson Problem (TSP) – MLP Optimizer Comparison

Comparison of five custom NumPy optimizers (**SGD**, **SGD with Momentum**, **Adam**, **RMSprop**, and **AdaGrad**) trained on a 100-city Travelling Salesperson Problem using a Multi-Layer Perceptron (MLP).

## Problem Overview
This project investigates how different gradient-based optimization algorithms affect the training stability, convergence speed, and solution quality of a Multi-Layer Perceptron (MLP) trained to approximate optimal tours for the **100-city Travelling Salesperson Problem (TSP)**. Each model predicts next-city transitions from pairwise distance features benchmarked against Nearest Neighbour and 2-Opt heuristics.

## Team Structure & Modules
* **Member 1:** Mathematical formulation of the TSP and problem definition
* **Member 2:** Dataset validation and 2-Opt tour preprocessing pipeline
* **Member 3:** PyTorch MLP model architecture implementation
* **Member 4:** Custom NumPy optimizer implementations (`SGD`, `SGD+Momentum`, `Adam`, `RMSprop`, `AdaGrad`) and unit tests (`src/`)
* **Member 5:** End-to-end training experiments, route evaluation, and performance visualizations (`experiments/`)

## Optimizer Benchmark Results

| Optimizer | LR | Final Loss | Test Success Rate (%) | Avg Epoch Time (s) | Total Time (s) | MLP Route Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGD** | 0.05 | 0.5239 | 75.56% | 0.0399 | 1.99 | 1051.95 |
| **SGD+Momentum** | 0.05 | 0.4980 | 76.38% | 0.0433 | 2.16 | 1116.34 |
| **Adam** | 0.001 | 0.3070 | 84.31% | 0.0530 | 2.65 | 1221.51 |
| **RMSprop** | 0.001 | 0.3568 | 82.62% | 0.0468 | 2.34 | 1179.02 |
| **AdaGrad** | 0.05 | 1.0537 | 57.69% | 0.0439 | 2.19 | 1290.40 |

*Baselines: Nearest Neighbour = **991.46** | Best 2-Opt Tour = **833.76***

## Performance Charts
<img width="1200" height="750" alt="chart3_time" src="https://github.com/user-attachments/assets/6cc5f589-3489-4881-95a6-f4e94d49850a" />
<img width="1200" height="750" alt="chart2_success_rate" src="https://github.com/user-attachments/assets/2baa45cb-ca32-44b9-b425-160bae6c6854" />
<img width="1200" height="750" alt="chart1_loss" src="https://github.com/user-attachments/assets/2b3bb247-04a5-4d06-980f-37fe61cec339" />
