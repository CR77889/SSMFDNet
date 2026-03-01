# SSMFDNet 

This repository contains the official PyTorch implementation of **SSMFDNet**.

---

## Environment

- Python: **3.8**
- PyTorch: **2.0.0 + CUDA 11.8** (example from our training logs)
- TorchVision: **0.15.1 + CUDA 11.8**
- OS: Ubuntu 20.04

### Install Dependencies

Create a clean environment first (Conda is recommended), then install requirements:

```bash
pip install -r requirements.txt
```

Install this repo in editable mode so `import basicsr` works:

```bash
pip install -e .
```

CGSSM uses `mamba_ssm.ops.selective_scan_interface`. If your environment does not have it, install `mamba-ssm`:

```bash
pip install mamba-ssm
```

---

## Datasets

Please organize datasets as follows:

```text
datasets/
  DFWB/
    train/
      ... your training images ...
    test/
      BSD68/
      CBSD68/
      Kodak24/
      McMaster/
      Set12/
      Urban100/

  SIDD/
    crop/
      input_crops/
      target_crops/
    val/
      SIDD/
        input_crops/
        target_crops/
    test/
      SIDD/
        ValidationNoisyBlocksSrgb.mat
        ValidationGtBlocksSrgb.mat
      DND/
        info.mat
        images_srgb/
          0001.mat
          0002.mat
          ...
          0050.mat
```

---

## Training

(1) Download the training datasets and place them under `datasets/DFWB` / `datasets/SIDD`.

(2) Run training from the repository root.

### Grayscale AWGN denoising

```bash
torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianGrayDenoising_SSMFDNet_Sigma15.yml --launcher pytorch

torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianGrayDenoising_SSMFDNet_Sigma25.yml --launcher pytorch

torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianGrayDenoising_SSMFDNet_Sigma50.yml --launcher pytorch
```

### Color AWGN denoising

```bash
torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianColorDenoising_SSMFDNet_Sigma15.yml --launcher pytorch

torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianColorDenoising_SSMFDNet_Sigma25.yml --launcher pytorch

torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/GaussianColorDenoising_SSMFDNet_Sigma50.yml --launcher pytorch
```

### Real-noise denoising (SIDD)

```bash
torchrun --nproc_per_node=2 --master_port=6414 basicsr/train.py \
  -opt options/RealDenoising_SSMFDNet.yml --launcher pytorch
```

## Testing 

Typical test configs are provided in `options/test_*.yml`..

### Grayscale AWGN denoising

1. Download the corresponding **test datasets** and place them under `datasets/DFWB/test/`.
2. Download the corresponding pretrained model and put it under:
   - Example: `experiments/GaussianGrayDenoising_SSMFDNet_Sigma15/models/`

```bash
python basicsr/test.py -opt options/test_GaussianGray_Sigma15.yml
python basicsr/test.py -opt options/test_GaussianGray_Sigma25.yml
python basicsr/test.py -opt options/test_GaussianGray_Sigma50.yml
```

### Color AWGN denoising

1. Download the corresponding **test datasets** and place them under `datasets/DFWB/test/`.
2. Download the corresponding pretrained model and put it under:
   - Example: `experiments/GaussianColorDenoising_SSMFDNet_Sigma15/models/`

```bash
python basicsr/test.py -opt options/test_GaussianColor_Sigma15.yml
python basicsr/test.py -opt options/test_GaussianColor_Sigma25.yml
python basicsr/test.py -opt options/test_GaussianColor_Sigma50.yml
```

### Real-noise denoising

1. Download the test data and place it under `datasets/test/SIDD/` 
2. Download the corresponding pretrained model and put it under:
   - Example: `experiments/RealDenoising_SSMFDNet/models/`

```
#SIDD
python evaluate/test_real_denoising_sidd.py
run evaluate_sidd.m
#DND(You should upload the generated mat files to the online server to get PSNR and SSIM.)
python evaluate/test_real_denoising_dnd.py
```

### Pretrained Weights

| Task                     | Setting | Checkpoint Link                                              |
| ------------------------ | ------- | ------------------------------------------------------------ |
| Gaussian Color Denoising | σ=15    | [Google Drive](https://drive.google.com/file/d/1PuuNukPQbfFleiAEkJuhyXPJo3jYjq9z/view?usp=drive_link) |
| Gaussian Color Denoising | σ=25    | [Google Drive](https://drive.google.com/file/d/1F-5A0Ty9IPmaCSocD4WcpTYCaK5QGO37/view?usp=drive_link) |
| Gaussian Color Denoising | σ=50    | [Google Drive](https://drive.google.com/file/d/14b03JXxvtLxyPprQg_Kg0x-VWVkU66-8/view?usp=drive_link) |
| Gaussian Gray Denoising  | σ=15    | [Google Drive](https://drive.google.com/file/d/17OaO_s6_Pa240qfrc5BCTK3jGzrsarGD/view?usp=drive_link) |
| Gaussian Gray Denoising  | σ=25    | [Google Drive](https://drive.google.com/file/d/1-noEpi7JnZ-qCYtjaWxw5LfR7-sOXEj2/view?usp=drive_link) |
| Gaussian Gray Denoising  | σ=50    | [Google Drive](https://drive.google.com/file/d/1ZpT2BIrM2_TPATcaR-e5HIZ8yI35GoR4/view?usp=drive_link) |
| Real Image Denoising     | SIDD    | [Google Drive](https://drive.google.com/file/d/1u62bvz8zgVgH4WpKpYTUJPKssSyk8RPl/view?usp=drive_link) |
| Real Image Denoising     | DND     | [DND benchmark ]([Benchmark – Darmstadt Noise Dataset](https://noise.visinf.tu-darmstadt.de/benchmark/#results_srgb)) SSMFDNet |

## License & Acknowledgements

This project is built upon a BasicSR-style pipeline.  
If you release this code publicly, please keep proper attribution and follow the original licenses of any third-party components you used.
