# HN-PSR

HN-PSR reconstructs one high-resolution image from a burst of low-resolution frames. The method estimates inter-frame motion and fits a hash-encoded neural field to the frames using a forward model of detector-pixel integration.

## Installation

HN-PSR requires Python 3.10 or later. GPU reconstruction requires a CUDA-enabled build of PyTorch. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
python -m pip install .
```

## Burst reconstruction

The input is a folder of two or more equal-sized frames of a static scene, with small, diverse subpixel shifts and a common field of view. The program reads frames in filename order. Supported formats are PNG, TIFF, JPEG, and BMP.

```sh
hnpsr reconstruct --input frames --output result --scale 4
```

The output folder must be new. CPU is the default, and `--device cuda` runs the fit on a CUDA GPU. The `--mode gray` option supports grayscale inputs, including 16-bit images. The `--pattern` option filters filenames, `--frames N` selects the first N matches, and `--epochs N` limits the number of optimization epochs. The same command is available as `python -m hnpsr reconstruct`.

- `reconstruction.png` is an 8-bit preview.
- `reconstruction.npy` stores the float32 intensities in [0, 1], with shape H × W for grayscale or H × W × 3 for RGB. A 4× run multiplies both input dimensions by four.

## Citation

Citation metadata is available in [CITATION.cff](CITATION.cff). The hash-convolutional representation follows the SWAN architecture. [Zhang and Cao, *Journal of Physics: Photonics* 8, 025014 (2026)](https://doi.org/10.1088/2515-7647/ae5f51)

