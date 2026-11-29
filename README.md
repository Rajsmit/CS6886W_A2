# Assignment 2: Model Compression for Deep Learning

**Course**: CS6886W - Systems Engineering for Deep Learning  
**Author**: Rajesh Kumar CS25M529

## Overview

This project implements training and custom model compression techniques for MobileNet-v2 on CIFAR-10. The key focus is on:

1. **Training**: Baseline MobileNet-v2 training on CIFAR-10
2. **Custom Compression**: Implementing custom quantization without using PyTorch quantization APIs
3. **Evaluation**: Measuring compression impact on in-memory model size and accuracy

## Project Structure

```
A2/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── cifar10_loader.py           # CIFAR-10 data loading
│   ├── models/
│   │   └── mobilenetv2.py              # MobileNet-v2 model
│   ├── training/
│   │   └── trainer.py                  # Training pipeline
│   ├── evaluation/
│   │   ├── evaluator.py                # Evaluation metrics
│   │   └── compression_results.py      # CSV and comparison plots
│   ├── compression/
│   │   ├── quantizer.py                # Custom quantization and storage
│   │   └── packed_model.py             # Packed inference adapters
│   └── utils/
│       ├── config.py                   # Active configuration and seeding
│       └── experiment_tracking.py      # One W&B run per configuration
├── train.py                             # Main training script
├── compress.py                          # Compression script
├── plot_training.py                     # Saved training-history plots
├── tests/test_compression.py            # Focused compression tests
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
```

# 1. Install dependencies
pip install -r requirements.txt

# 2. Training Baseline Model

Train MobileNet-v2 on CIFAR-10:

```powershell
python train.py
```
### Plot baseline training curves

```powershell
python plot_training.py --checkpoint checkpoints\latest.pt --output-dir results
```

# 3. Model Compression

Apply custom quantization to trained model:

```powershell
python compress.py
```


```powershell
# One weight/activation configuration
python compress.py --checkpoint checkpoints\best.pt --weight-bits 8 --activation-bits 8 --per-channel
# Eight combinations, each evaluated independently from the baseline
python compress.py --checkpoint checkpoints\best.pt --weight-bits 8 6 5 4 --activation-bits 8 6 --per-channel
# Disable activation compression
python compress.py --checkpoint checkpoints\best.pt --weight-bits 8 --weights-only
```

# 4. View results
cat results/compression_results.json