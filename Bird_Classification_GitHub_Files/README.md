# Fine-Grained Bird Species Classification

DATASCI 507 final project by Junpu Li.

## Run on Colab

Download this project ZIP, upload it to Colab, and select a GPU runtime. Install the requirements if a package is missing. If Colab already has working CUDA-enabled PyTorch and torchvision, keep its installed versions.

```bash
unzip -q Bird_Classification_Final_Starter.zip -d /content
cd /content/bird_final
python -m pip install -r requirements.txt
```

Download CUB-200-2011 from [CaltechDATA](https://data.caltech.edu/records/65de6-vp158) and extract the archive. Pass the directory containing `images.txt`, `bounding_boxes.txt`, and the `images/` folder to `--data`. This is the same archive used in the proposal.

In Colab, run this Python cell once the archive has been extracted in `/content`:

```python
!python -u /content/bird_final/train.py --data /content/CUB_200_2011 --out /content/bird_results
```

The script runs ResNet-18 and ViT-B/16 on full images and annotated crops. Each of the four conditions runs both full fine-tuning and a logistic regression probe with seeds 42, 123, and 2026. It downloads the torchvision ImageNet-1K weights at first use. Use a new output directory on rerun. The optional `--models resnet18 --seeds 42 --epochs 1` flags run a shorter diagnostic. If GPU memory is insufficient, lower `--batch-size` for the full run.

## Experimental protocol

- The experiment uses the proposal's 50 categories and official split. Each seed creates a stratified 80/20 training and validation split from the official training partition. The same seed uses the same image IDs across conditions.
- The linear probe standardizes frozen features using training data only, then fits logistic regression. Fine-tuning updates all parameters and selects the checkpoint with the highest validation accuracy among three epochs.
- The official test split is shared across all configurations. The proposal used it for a preliminary baseline. Variation across seeds captures sensitivity to the training partition and, for fine-tuning, model initialization and batch order.
- Training timing for fine-tuning includes validation. Probe feature extraction is reported separately because features are cached across seeds. Timing includes data loading where applicable and reflects this runtime.

## Outputs

- `runs.csv` and `summary.csv` contain individual and aggregated results. Accuracy and macro F1 are stored as fractions. Standard deviations are sample standard deviations.
- `accuracy.pdf` and `macro_f1.pdf` show means and standard deviations.
- `predictions.csv`, `confusions.csv`, and `cm_*.npy` provide error analysis. Pair counts in `confusions.csv` pool predictions across repeated evaluations of the same test set, so they are not unique image counts.
- The three contrast CSVs contain paired differences by seed. Multiply fractions by 100 to report accuracy differences in percentage points.
- `training_history.csv` contains epoch-level training and validation accuracy.

Use the course-linked [IEEE conference template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn) for the final PDF. Commit the executable code and its documentation to GitHub, include the final report in the repository, and submit the PDF and a TXT file containing the repository URL. For a private repository, contact the instruction team to arrange collaborator access.
