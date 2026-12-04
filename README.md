# Show, Attend and Tell — Image Captioning in PyTorch

Academic team project reproducing and extending the visual attention approach of Xu et al. (ICML 2015). The implementation combines a pretrained ResNet-50 image encoder with recurrent caption decoders, explores deterministic and stochastic attention, and compares encoder fine-tuning and a GRU alternative.

## Highlights

- Five model variants implemented in PyTorch on Flickr8k.
- Soft and hard spatial attention, including REINFORCE with a moving-average baseline and entropy regularization.
- Greedy decoding, length-normalized beam search, and word-level attention visualization.
- Partial encoder fine-tuning improved historical validation BLEU-4 from **20.61 to 22.06** (+7.0% relative).
- GRU decoder reduced trainable decoder parameters from 10.13M to 7.63M (24.6% reduction); final GRU BLEU was not recovered.

## Architecture

```mermaid
flowchart LR
    A[Image 224 x 224] --> B[ResNet-50 encoder]
    B --> C[49 spatial features x 2048]
    C --> D[Visual attention]
    D --> E[LSTM or GRU decoder]
    E --> F[Next word]
    E --> D
```

| Variant | Key idea |
|---|---|
| No attention | Mean-pooled image representation + LSTM |
| Soft attention | Differentiable weighted spatial context + LSTM |
| Hard attention | Sampled spatial context during training, REINFORCE and paper-style LSTM |
| Fine-tuned encoder | Soft attention with the final ResNet block unfrozen |
| GRU attention | Replace the LSTM cell with a GRU |

## Recovered experimental results

Historical run: 4,000 Flickr8k images, 20,000 image-caption pairs, 90/10 image-level split (3,600 training and 400 validation images). Scores below are from saved notebook outputs, not a fresh run or independent test set. BLEU scores are scaled to 0–100.

| Model | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | Token accuracy |
|---|---|---:|---:|---:|---:|---:|
| No attention | Greedy | 43.99 | 7.95 | 1.44 | 0.37 | 29.28% |
| Soft attention | Greedy | 59.01 | 41.62 | 28.46 | 19.16 | 39.58% |
| Soft attention | Beam 5 | 60.51 | 43.40 | 30.53 | 20.61 | 39.58% |
| Hard attention | Beam 5 | 57.87 | 40.08 | 27.28 | 18.59 | 38.18% |
| Fine-tuned encoder | Beam 5 | 62.12 | 44.67 | 31.58 | **22.06** | 39.73% |
| GRU attention | Beam 5 | — | — | — | — | — |

![Recovered BLEU-4 comparison](results/bleu4.png)

Raw selected historical logs and structured metrics are in [`results/`](results/). The GRU training log is available; its final evaluation did not appear in the recovered outputs. Token accuracy is measured with teacher forcing, not free-running caption accuracy.

## Getting started

Use Python 3.12 (the recovered notebook used 3.12.7). A CUDA-capable GPU is recommended. Install compatible PyTorch and torchvision builds for your platform using the [PyTorch installation guide](https://pytorch.org/get-started/locally/) if GPU support is needed. Exact historical package versions were not recorded.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

Download Flickr8k separately (the original notebook used [this dataset distribution](https://www.kaggle.com/datasets/adityajn105/flickr8k)). Follow its terms; images and captions are not redistributed here. Arrange files as follows:

```text
data/flickr8k/
├── Images/
│   └── *.jpg
└── captions.txt
```

Open `Show_Attend_and_Tell.ipynb` from the repository root, select the environment kernel, and run cells in order. Change `DATA_DIR` or set `FLICKR8K_DIR` if needed. The first run downloads pretrained encoder weights and training creates local checkpoints. The default subset is 4,000 images. Full execution can take substantial time and has not been re-tested after packaging.

## Repository contents

- `Show_Attend_and_Tell.ipynb`: implementation and experiment workflow (historical outputs cleared for publication).
- `requirements.txt`: runtime dependencies, not an exact environment lock.
- `results/validation_metrics.csv`: recovered final validation metrics.
- `results/saved_metrics.txt`: selected original text outputs.
- `results/bleu4.png`: chart generated from recovered metrics.

## Limitations and future work

This is an adaptation, not an exact replication of published results: it uses ResNet-50 rather than the paper's VGG encoder and a reduced dataset. Vocabulary construction precedes the split, so validation vocabulary frequencies influence token selection. A stronger protocol would build vocabulary from training captions only, use an independent test set, select checkpoints consistently, compare decoding settings uniformly, and repeat experiments across seeds. Hard-attention loss uses a different normalization/objective and should not be directly compared with other loss values. No claim is made that GRU matches LSTM caption quality or that results exceed the original paper. Attention maps are qualitative illustrations.

## Credits and reference

Developed as a collaborative academic project. Credit belongs to all original team contributors; this repository does not imply sole authorship.

Xu, K. et al. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. ICML, PMLR 37, 2048–2057. [Paper](https://proceedings.mlr.press/v37/xuc15.html).
