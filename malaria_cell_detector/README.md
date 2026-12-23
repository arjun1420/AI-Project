# Malaria Cell Detector — CNN Website

A college-project starter website that uses a Convolutional Neural Network (CNN) to classify microscopic cell images into the two labels used by the NIH Malaria Cell Images dataset: **Parasitized** and **Uninfected**.

## Features

- Responsive project website with project overview and CNN workflow.
- Image upload and preview (PNG/JPG, up to 8 MB).
- Flask prediction endpoint connected to a TensorFlow/Keras model.
- CNN training script with a training/validation split, data augmentation, early stopping, and model checkpointing.
- Saves training history and final metrics to `models/model_metadata.json`.

## Important limitation

The ZIP contains the website and training code, **not a pretrained model or the NIH image dataset**. The prediction feature becomes active only after you add the dataset and successfully train the model. Until then, the site displays a setup status and does not invent prediction results.

This is an educational student project, not a medical device. It has not been clinically validated. Never use its output for diagnosis, treatment, or medical decisions.

## 1. Requirements

- Python 3.10–3.12 recommended.
- A computer with enough memory to train a CNN. A supported GPU is optional; CPU training may take longer.

Create and activate a virtual environment (recommended):

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Add the dataset

Obtain the NIH Malaria Cell Images dataset from its official/public distribution. Extract and arrange it so these two folders exist:

```text
dataset/
└── cell_images/
    ├── Parasitized/
    └── Uninfected/
```

The folder names and capitalization must match. Each folder should contain its class images directly. The training script uses an 80/20 training/validation split.

## 3. Train the CNN

From the project root, run:

```bash
python train.py --epochs 12
```

You can change the number of epochs, for example `--epochs 8`. The script saves:

- `models/malaria_cnn.keras` — trained CNN used by the website.
- `models/model_metadata.json` — class order and training/validation metrics.

The output class order is fixed: index 0 = `Parasitized`, index 1 = `Uninfected`.

## 4. Start the website

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Upload a PNG/JPG cell image and select **Analyze image**.

## 5. Project structure

```text
malaria_cell_detector/
├── app.py                      # Flask website and prediction API
├── train.py                    # CNN training script
├── requirements.txt
├── README.md
├── dataset/
│   └── README.md                # Dataset folder instructions
├── models/                      # Created model files go here
├── templates/
│   └── index.html               # Website page
└── static/
    ├── css/style.css            # Website styling
    └── js/main.js               # Upload, preview, prediction UI
```

## Troubleshooting

- **Model not trained:** check that `models/malaria_cnn.keras` exists. Run `python train.py --epochs 12` after adding the dataset.
- **Missing dataset folder:** check the exact `dataset/cell_images/Parasitized` and `dataset/cell_images/Uninfected` paths.
- **TensorFlow installation issue:** use a supported Python version and install inside a fresh virtual environment.
- **Prediction error:** retrain using this project's `train.py`; the website expects a two-class model with the class order documented above.

## Academic note

Report both accuracy and class-sensitive metrics such as precision, recall, and a confusion matrix when evaluating the project. A random validation split is not proof of generalization to clinical samples or images from other microscopes and sources. Include dataset limitations and the need for expert review in your presentation.
