# CUDA Neural Network Training Results

## Quick, Draw! Doodle Classifier

Training completed on **December 31, 2025**

---

## Hardware

| Component | Details |
|-----------|---------|
| GPU | NVIDIA GeForce RTX 3090 |
| VRAM | 24.00 GB |
| Compute Capability | 8.6 |
| Multiprocessors | 82 |
| Max Threads/Block | 1024 |
| Warp Size | 32 |

---

## Dataset

**Source**: [Google Quick, Draw! Dataset](https://quickdraw.withgoogle.com/data)

| Split | Samples | Batches |
|-------|---------|---------|
| Train | 100,000 | 782 |
| Validation | 10,000 | 79 |
| Test | 10,000 | 79 |

**Classes** (10 categories):
| Label | Category |
|-------|----------|
| 0 | cat |
| 1 | dog |
| 2 | fish |
| 3 | bird |
| 4 | apple |
| 5 | banana |
| 6 | car |
| 7 | bicycle |
| 8 | house |
| 9 | tree |

---

## Network Architecture

```
============================================================
                     Network Summary
============================================================
Layer                Type                      Parameters
------------------------------------------------------------
Layer 0              Linear (784→512)              401,920
Layer 1              ReLU                                0
Layer 2              Dropout (0.2)                       0
Layer 3              Linear (512→256)              131,328
Layer 4              ReLU                                0
Layer 5              Dropout (0.2)                       0
Layer 6              Linear (256→128)               32,896
Layer 7              ReLU                                0
Layer 8              Linear (128→10)                 1,290
Layer 9              Softmax                             0
------------------------------------------------------------
Total                                              567,434
============================================================
Total trainable parameters: 567,434 (2.16 MB)
```

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 128 |
| Epochs | 20 |
| Initial Learning Rate | 0.01 |
| LR Decay | 0.95 per epoch |
| Momentum | 0.9 |
| Dropout Rate | 0.2 |
| Optimizer | SGD with Momentum |
| Weight Init | He Initialization |

---

## Training Log

```
Epoch  1/20 | loss: 0.8995 | train_acc: 70.74% | val_acc: 80.22% | 56334.9 samples/s | lr: 0.01000
Epoch  2/20 | loss: 0.6292 | train_acc: 79.93% | val_acc: 82.50% | 56355.0 samples/s | lr: 0.00950
Epoch  3/20 | loss: 0.5530 | train_acc: 82.54% | val_acc: 83.87% | 55883.2 samples/s | lr: 0.00903
Epoch  4/20 | loss: 0.5027 | train_acc: 84.04% | val_acc: 85.03% | 38565.5 samples/s | lr: 0.00857
Epoch  5/20 | loss: 0.4681 | train_acc: 85.09% | val_acc: 85.20% | 32118.5 samples/s | lr: 0.00815
Epoch  6/20 | loss: 0.4377 | train_acc: 86.08% | val_acc: 85.43% | 32069.0 samples/s | lr: 0.00774
Epoch  7/20 | loss: 0.4111 | train_acc: 86.86% | val_acc: 86.05% | 32063.6 samples/s | lr: 0.00735
Epoch  8/20 | loss: 0.3896 | train_acc: 87.41% | val_acc: 86.20% | 32055.6 samples/s | lr: 0.00698
Epoch  9/20 | loss: 0.3710 | train_acc: 87.97% | val_acc: 86.28% | 31960.0 samples/s | lr: 0.00663
Epoch 10/20 | loss: 0.3514 | train_acc: 88.61% | val_acc: 86.67% | 32084.3 samples/s | lr: 0.00630
Epoch 11/20 | loss: 0.3365 | train_acc: 89.10% | val_acc: 86.40% | 32094.1 samples/s | lr: 0.00599
Epoch 12/20 | loss: 0.3189 | train_acc: 89.58% | val_acc: 86.76% | 32077.7 samples/s | lr: 0.00569
Epoch 13/20 | loss: 0.3084 | train_acc: 89.96% | val_acc: 86.88% | 31995.4 samples/s | lr: 0.00540
Epoch 14/20 | loss: 0.2952 | train_acc: 90.38% | val_acc: 86.87% | 32003.9 samples/s | lr: 0.00513
Epoch 15/20 | loss: 0.2847 | train_acc: 90.61% | val_acc: 86.87% | 31978.3 samples/s | lr: 0.00488
Epoch 16/20 | loss: 0.2727 | train_acc: 91.05% | val_acc: 86.93% | 32086.9 samples/s | lr: 0.00463
Epoch 17/20 | loss: 0.2652 | train_acc: 91.29% | val_acc: 86.79% | 31992.8 samples/s | lr: 0.00440
Epoch 18/20 | loss: 0.2536 | train_acc: 91.70% | val_acc: 87.03% | 31987.7 samples/s | lr: 0.00418
Epoch 19/20 | loss: 0.2460 | train_acc: 91.96% | val_acc: 87.00% | 32068.6 samples/s | lr: 0.00397
Epoch 20/20 | loss: 0.2403 | train_acc: 92.01% | val_acc: 87.03% | 31994.0 samples/s | lr: 0.00377
```

---

## Final Results

| Metric | Value |
|--------|-------|
| **Total Training Time** | 57.9 seconds |
| **Throughput** | ~32,000 samples/sec |
| **Final Training Accuracy** | 92.01% |
| **Best Validation Accuracy** | 87.03% |
| **Test Accuracy** | **87.44%** |

---

## Implementation Highlights

This neural network was implemented **from scratch in CUDA C++** without using cuBLAS or cuDNN:

- **Custom CUDA Kernels**: Matrix multiplication (naive + tiled with shared memory), ReLU, Softmax, Cross-Entropy Loss, SGD with Momentum, Dropout, He Initialization
- **Tiled Matrix Multiplication**: Uses 16x16 tiles in shared memory for ~10-20x speedup over naive implementation
- **Numerically Stable Softmax**: Subtracts max before exponentiation to prevent overflow
- **Inverted Dropout**: Scales activations during training so no scaling needed at inference
- **Model Persistence**: Full save/load functionality for trained models

---

## Files

- Training executable: `build/bin/train_doodles.exe`
- Test executable: `build/bin/cuda_nn_tests.exe`
- Dataset: `data/quickdraw/{train,val,test}/data.bin`
