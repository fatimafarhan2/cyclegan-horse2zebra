# CycleGAN — Horse ↔ Zebra Image Translation

PyTorch implementation of **CycleGAN** for unpaired image-to-image translation, applied to the Horse2Zebra dataset. Built from scratch as a self-directed learning project, with detailed inline comments throughout the notebook explaining every architectural and training decision.

> **Paper:** [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593)
> Jun-Yan Zhu, Taesung Park, Phillip Isola, Alexei A. Efros — ICCV 2017

> **Reference implementation:** [Aladdin Persson's ML Collection](https://github.com/aladdinpersson/Machine-Learning-Collection/tree/master/ML/Pytorch/GANs/CycleGAN)

---

## What is CycleGAN?

CycleGAN learns to translate images between two domains **without paired training data** — meaning you don't need a horse photo and its corresponding zebra photo. You just need a collection of horse images and a separate collection of zebra images, and the model figures out the mapping on its own.

It achieves this using two key ideas:

**Adversarial Loss** — Two generators (Horse→Zebra and Zebra→Horse) try to fool two discriminators into thinking their outputs are real. This pushes the generators to produce realistic-looking images.

**Cycle Consistency Loss** — If you translate a horse to a zebra and then back again, you should get the original horse. This constraint (Horse → Zebra → Horse ≈ Horse) prevents the generators from producing arbitrary outputs unrelated to the input, and is the core insight of the paper.

**Identity Loss** — If you feed a zebra into the Zebra generator, it should come out unchanged. This stabilizes training and preserves color characteristics.

The full generator loss looks like this:

```
G_loss = GAN_loss + λ_cycle * Cycle_loss + λ_identity * Identity_loss
```

where `λ_cycle = 10` and `λ_identity = 2.0` in this implementation.

---

## Architecture

### Generator (ResNet-based)

The generator follows an encoder–residual–decoder structure:

```
Input Image (3, 256, 256)
        ↓
Initial Conv Layer   → (64, 256, 256)   [kernel=7, large receptive field]
        ↓
Downsample × 2       → (128, 128, 128) → (256, 64, 64)
        ↓
Residual Blocks × 9  → (256, 64, 64)   [learn modifications, not a new image]
        ↓
Upsample × 2         → (128, 128, 128) → (64, 256, 256)
        ↓
Final Conv + Tanh    → (3, 256, 256)   [output in [-1, 1]]
```

Each `ConvBlock` uses **InstanceNorm** (not BatchNorm) — normalizes per image independently, which is crucial for style transfer tasks since it doesn't mix statistics across images in a batch.

The **Residual Blocks** implement skip connections (`x + block(x)`), allowing the network to learn only the modifications needed rather than regenerating the image from scratch.

### Discriminator (PatchGAN)

Rather than classifying the whole image as real or fake, the discriminator operates on **patches** — it outputs a 16×16 grid of real/fake predictions, each covering a local region of the image. This enforces local texture realism rather than just global plausibility.

```
Input Image (3, 256, 256)
        ↓
Initial Conv + LeakyReLU   → (64, 128, 128)
        ↓
Block: 64 → 128, stride=2  → (128, 64, 64)
Block: 128 → 256, stride=2 → (256, 32, 32)
Block: 256 → 512, stride=1 → (512, 31, 31)
        ↓
Final Conv → (1, 16, 16)   [patch-level real/fake predictions]
```

Each `Block` uses `Conv2d → InstanceNorm → LeakyReLU(0.2)` with `padding_mode="reflect"` to handle borders naturally.

---

## Dataset

**Horse2Zebra** from Kaggle — [balraj98/horse2zebra-dataset](https://www.kaggle.com/datasets/balraj98/horse2zebra-dataset)

```
data/
├── trainA/   ← Horse training images
├── trainB/   ← Zebra training images
├── testA/    ← Horse test images
└── testB/    ← Zebra test images
```

The dataset uses unpaired images — no correspondence between individual horse and zebra photos is required.

A custom `HorseZebraDataset` class handles loading both domains. Since the two domains may have different numbers of images, the dataset length is set to `max(len(horses), len(zebras))` and images are cycled via modulo indexing.

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Image size | 256 × 256 |
| Batch size | 1 |
| Epochs | 10 |
| Learning rate | 1e-5 |
| Optimizer | Adam (β₁=0.5, β₂=0.999) |
| λ\_cycle | 10 |
| λ\_identity | 2.0 |
| Precision | Mixed (FP16 via `torch.cuda.amp`) |

Mixed precision training (`autocast` + `GradScaler`) is used throughout — FP16 for forward passes, FP32 where numerical stability matters. This reduces GPU memory usage and speeds up training without sacrificing accuracy.

Checkpoints are saved after every epoch to Google Drive and can be resumed via `LOAD_MODEL = True`.

---

## Project Structure

```
cyclegans.ipynb          ← Full implementation (Discriminator, Generator,
                            Dataset, Config, Training loop)

Google Drive Layout:
/MyDrive/
├── data/
│   ├── trainA/          ← Horse training images
│   ├── trainB/          ← Zebra training images
│   ├── testA/           ← Horse test images
│   └── testB/           ← Zebra test images
└── cyclegan_results/
    ├── genh.pth.tar           ← Generator (Zebra → Horse) checkpoint
    ├── genz.pth.tar           ← Generator (Horse → Zebra) checkpoint
    ├── critich.pth.tar        ← Discriminator H checkpoint
    ├── criticz.pth.tar        ← Discriminator Z checkpoint
    ├── horse2zebra/
    │   ├── real_horse/        ← Saved real horse inputs
    │   └── fake_zebra/        ← Saved translated zebra outputs
    └── zebra2horse/
        ├── real_zebra/        ← Saved real zebra inputs
        └── fake_horse/        ← Saved translated horse outputs
```

Results are saved every 500 iterations per epoch. Images are denormalized from `[-1, 1]` back to `[0, 1]` before saving (`image * 0.5 + 0.5`).

---

## Setup & Usage

### 1. Mount Google Drive and set up data

Open `cyclegans.ipynb` in Google Colab. Mount your Drive and place the dataset at `/MyDrive/data/` with the folder structure above. Create the results directories or let the training loop handle it.

### 2. Install dependencies

```bash
pip install torch albumentations Pillow
```

### 3. Configure paths

In the Config section of the notebook:

```python
TRAIN_DIR = "/content/drive/MyDrive/data"
RESULTS_DIR = "/content/drive/MyDrive/cyclegan_results"
LOAD_MODEL = False   # Set True to resume from checkpoint
SAVE_MODEL = True
```

### 4. Run training

Execute all cells in order. The training loop will print discriminator statistics (H\_real / H\_fake averages) via tqdm and save sample outputs to Drive every 500 iterations.

---

## Key Implementation Notes

- **Reflection padding** (`padding_mode="reflect"`) is used throughout instead of zero padding — mirrors the image at borders so edges look natural and avoids edge artifacts.
- **`detach()`** is called on fake images when training the discriminator so gradients don't flow back into the generator during that step.
- **Seed everything** (`seed=42`) is set for reproducibility across `random`, `numpy`, `torch`, and CUDA.
- The learning rate is explicitly reset when loading checkpoints to avoid inheriting a stale LR from a previous run.

---

## Dependencies

- Python 3.x
- PyTorch
- Albumentations
- Pillow
- torchvision
- tqdm
- NumPy

---

## References

```bibtex
@inproceedings{zhu2017unpaired,
  title={Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks},
  author={Zhu, Jun-Yan and Park, Taesung and Isola, Phillip and Efros, Alexei A.},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year={2017}
}
```
