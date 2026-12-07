# Deep Learning Projects: ANN, CNN and Transformer

A collection of three hands-on deep learning notebooks covering neural-network classification, image recognition, and next-token language modelling. Each notebook is implemented as an independent experiment and demonstrates a different family of deep learning architectures.

## Projects at a Glance

| Project | Task | Framework | Dataset |
|---|---|---|---|
| Artificial Neural Network (ANN) | Binary classification | PyTorch | Synthetic two-moons dataset |
| Convolutional Neural Network (CNN) | Cat vs Dog image classification | TensorFlow / Keras | Kaggle `anthonytherrien/dog-vs-cat` |
| Mini Transformer | Next-token prediction and text generation | PyTorch | One short, hard-coded sentence |

---

# 1. Artificial Neural Network (ANN) – Binary Classification

## Overview

This notebook implements a feed-forward neural network (multi-layer perceptron / MLP) in PyTorch to classify samples from the two-moons dataset into two classes. It also compares ReLU, Tanh, and LeakyReLU activation functions to observe how they affect training behaviour and the learned decision boundary.

## Objectives

- Generate and explore a two-class synthetic dataset.
- Build and train a multi-layer perceptron.
- Understand forward propagation, loss calculation, backpropagation, and parameter updates.
- Visualize training loss and the model's decision boundary.
- Evaluate predictions using a classification report, confusion matrix, and ROC-AUC.
- Compare different hidden-layer activation functions.

## Dataset

The notebook creates the dataset using `sklearn.datasets.make_moons`.

| Property | Value |
|---|---|
| Samples | 1,000 |
| Input features | 2 numerical features |
| Classes | 2 |
| Noise | 0.2 |
| Train/test split | 80% / 20% |
| Split random state | 42 |

The data is generated in the notebook; no external dataset download is required.

## Model Architecture

The baseline MLP uses the following layers:

```text
Input (2 features)
       |
Fully Connected (2 → 16)
       |
ReLU
       |
Fully Connected (16 → 8)
       |
ReLU
       |
Fully Connected (8 → 1)
       |
Sigmoid
       |
Binary output
```

The sigmoid output represents the predicted probability for the positive class. A threshold of `0.5` is used to convert probabilities into class predictions.

## Training Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Loss function | Binary Cross-Entropy (`BCELoss`) |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Epochs | 150 |
| Classification threshold | 0.5 |
| Random seeds | NumPy and PyTorch: 42 |

## Activation Function Experiment

The notebook trains configurable versions of the MLP using:

- **ReLU** – Rectified Linear Unit.
- **Tanh** – Hyperbolic tangent.
- **LeakyReLU** – ReLU variant with a small negative slope (`0.1`).

It compares training-loss curves, test-accuracy curves, and decision-boundary plots for the three activation functions.

## Evaluation and Visualizations

- Two-moons dataset scatter plot.
- Training-loss timeline.
- ANN decision-boundary visualization.
- Classification report.
- Confusion matrix.
- ROC curve and ROC-AUC score.
- Activation-function loss and accuracy comparison.
- Decision-boundary comparison across activation functions.

## Technologies

Python, PyTorch, NumPy, Matplotlib, scikit-learn, and Seaborn.

---

# 2. Convolutional Neural Network (CNN) – Cat vs Dog Classification

## Overview

This notebook builds a Convolutional Neural Network using TensorFlow/Keras to classify images into two categories: cats and dogs. It downloads the dataset with KaggleHub, prepares training and validation datasets, trains a three-convolution-layer CNN, predicts a separately uploaded image, and evaluates the model on the validation data.

## Objectives

- Obtain the cat-and-dog image dataset through KaggleHub.
- Load images from class directories.
- Resize and normalize images.
- Apply data augmentation during training.
- Build and train a CNN for binary image classification.
- Predict the category of an uploaded image.
- Evaluate validation performance using a classification report and confusion matrix.

## Dataset

- Kaggle dataset identifier: `anthonytherrien/dog-vs-cat`.
- Dataset folder used by the notebook: `animals`.
- Class names: detected from the dataset folders and sorted alphabetically.
- Image dimensions: `150 × 150` pixels.
- Image channels: 3 (RGB).
- Batch size: 32.
- Training/validation split: 80% / 20%.
- Split seed: 123.

The notebook uses `image_dataset_from_directory` to create the training and validation datasets.

## Preprocessing and Data Augmentation

**Preprocessing**
- Resize images to `150 × 150`.
- Rescale pixel values by `1/255`, placing them in the `[0, 1]` range.
- Prefetch batches using `tf.data.AUTOTUNE`.

**Training-time augmentation**
- Random horizontal flip.
- Random rotation with factor `0.15`.
- Random zoom with factor `0.15`.

## CNN Architecture

```text
Input image (150 × 150 × 3)
          |
Data augmentation
          |
Conv2D (32 filters, 3 × 3, ReLU)
          |
MaxPooling2D (2 × 2)
          |
Conv2D (64 filters, 3 × 3, ReLU)
          |
MaxPooling2D (2 × 2)
          |
Conv2D (128 filters, 3 × 3, ReLU)
          |
MaxPooling2D (2 × 2)
          |
Flatten
          |
Dense (512, ReLU)
          |
Dropout (0.5)
          |
Dense (1, Sigmoid)
          |
Binary prediction
```

## Training Configuration

| Setting | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Loss function | Binary Cross-Entropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 32 |
| Image size | 150 × 150 |

## Single-Image Prediction

The notebook provides a `predict_single_image(image_path)` function. It:

1. Loads an image and resizes it to `150 × 150`.
2. Converts it to an array and rescales pixel values.
3. Runs the image through the trained model.
4. Applies a `0.5` threshold to the sigmoid score.
5. Displays the image with the predicted label and score.

The notebook uses Google Colab's `files.upload()` interface to select the image.

**Label-mapping check:** The directory loader assigns numeric labels based on the sorted `class_names`. The prediction display interprets scores at or above `0.5` as DOG and scores below `0.5` as CAT. Confirm that the printed class order maps numeric label `1` to DOG and label `0` to CAT before interpreting predictions.

## Evaluation

The notebook evaluates the model on the validation dataset and reports:

- Validation loss.
- Validation accuracy.
- Classification report.
- Confusion matrix.

The actual metrics are produced when the notebook is run; they can vary with the dataset version and runtime.

## Technologies

Python, TensorFlow, Keras, KaggleHub, NumPy, Matplotlib, scikit-learn, and Seaborn.

---

# 3. Mini Transformer – Next-Token Prediction

## Overview

This notebook implements a small decoder-style Transformer language model in PyTorch. The model learns to predict the next token in a short sentence and generates a continuation from a starting prompt.

The implementation demonstrates tokenization, vocabulary creation, token embeddings, learned positional embeddings, causal self-attention, a feed-forward network, and autoregressive generation.

## Objectives

- Tokenize a text corpus and construct a vocabulary.
- Convert tokens into integer IDs.
- Create input and next-token target sequences.
- Implement query, key, and value projections.
- Apply a causal attention mask.
- Combine token embeddings and positional embeddings.
- Train a Transformer block for next-token prediction.
- Generate text from a starting prompt.
- Inspect next-token probabilities and evaluate predictions.

## Corpus and Tokenization

The notebook uses the following single sentence as its complete training corpus:

> All the world's a stage, and all the men and women merely players.

A regular expression extracts words (including apostrophe-containing words) and the punctuation marks `.` and `,`. The vocabulary is created from the sorted set of unique tokens.

The notebook reports a vocabulary size of 13 for this sentence.

**Training sequence construction**

- Input sequence: all token IDs except the final token.
- Target sequence: all token IDs except the first token.

Thus, each input position is trained to predict the following token.

## Model Architecture

The model is composed of the following parts:

1. **Token embedding:** maps each token ID to a learned vector.
2. **Positional embedding:** adds learned position information to token embeddings.
3. **Causal self-attention:** projects the input into queries, keys, and values; computes scaled dot-product attention; and applies a lower-triangular mask so a position cannot attend to future positions.
4. **Output projection:** projects the attention result back to the model dimension.
5. **Residual connections and layer normalization:** used around the attention and feed-forward sublayers.
6. **Feed-forward network:** linear layer, ReLU, and a second linear layer.
7. **Vocabulary projection:** produces next-token logits for every vocabulary item.

```text
Token IDs
    |
Token Embedding + Positional Embedding
    |
Layer Normalization
    |
Causal Self-Attention (Q, K, V)
    |
Output Projection + Residual Connection
    |
Layer Normalization
    |
Feed-Forward Network (Linear → ReLU → Linear)
    |
Residual Connection
    |
Linear Vocabulary Projection
    |
Next-token logits
```

The notebook implements one Transformer block and one attention head. It does not implement a multi-layer, multi-head Transformer.

## Model and Training Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Model dimension (`D_MODEL`) | 64 |
| Feed-forward dimension (`D_FF`) | 128 |
| Transformer blocks | 1 |
| Attention heads | 1 |
| Epochs | 150 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Loss function | Cross-Entropy |
| Random seed | 42 |

## Text Generation

The notebook defines:

```python
generate_text(model, start_str, length)
```

The function tokenizes the starting text, obtains the model's next-token probability distribution, samples a token using `torch.multinomial`, and appends it to the sequence. It repeats this process for the requested generation length.

The prompt must use tokens that exist in the notebook's vocabulary. This implementation is a small demonstration and is not designed to accept arbitrary natural-language prompts.

## Next-Token Probability Inspection

The notebook also defines:

```python
trace_next_token_prediction(model, prompt_text)
```

This function:
- Converts the prompt into token IDs.
- Runs the prompt through the model.
- Calculates the final position's logits and softmax probabilities.
- Displays the vocabulary with logit scores and next-token probabilities.
- Prints the highest-probability next token.

## Evaluation

The notebook generates a confusion matrix and classification report by comparing predicted next-token IDs with target IDs from the same training sequence.

This is an **in-sample evaluation**: there is no separate held-out test corpus. The resulting metrics therefore describe performance on this tiny training example, not general language-model quality.

## Technologies

Python, PyTorch, pandas, Matplotlib, Seaborn, and scikit-learn.

---

# Setup and Execution

## Requirements

The notebooks use different deep learning frameworks. Install the dependencies required by the notebook you intend to run.

### ANN

```bash
pip install torch numpy matplotlib scikit-learn seaborn jupyter
```

### CNN

```bash
pip install tensorflow kagglehub numpy matplotlib scikit-learn seaborn
```

The CNN notebook uses Google Colab's file-upload module for single-image prediction. Google Colab is the simplest environment for running the notebook without modifying that section. If running locally, replace the Colab upload code with a local image path or another upload method.

### Transformer

```bash
pip install torch pandas matplotlib seaborn scikit-learn jupyter
```

## Run in Google Colab

1. Open the required `.ipynb` notebook in Google Colab.
2. Install any missing dependencies.
3. Run the notebook cells in order, from top to bottom.
4. For the CNN notebook, allow KaggleHub to download the dataset and upload an image when prompted.
5. Review the plots, predictions, and evaluation outputs.

## Suggested Repository Structure

```text
Deep-Learning-Projects/
│
├── README.md
│
├── ANN/
│   └── ANN (1).ipynb
│
├── CNN/
│   └── CNN.ipynb
│
└── Transformer/
    └── TRANSFORMER.ipynb
```

You can rename `ANN (1).ipynb` to `ANN.ipynb` if you prefer a cleaner filename. Update the folder and file names in this example to match your actual GitHub repository.

---

# Learning Outcomes

Through these three notebooks, the collection demonstrates:

- **ANN:** dense neural networks, activation functions, binary cross-entropy, Adam optimization, backpropagation, decision boundaries, and binary classification metrics.
- **CNN:** convolution, pooling, feature extraction, image preprocessing, data augmentation, dropout, sigmoid-based binary classification, and image-model evaluation.
- **Transformer:** tokenization, embeddings, positional information, query-key-value projections, scaled dot-product causal attention, residual connections, layer normalization, next-token training, and autoregressive sampling.

# Limitations and Scope

- The ANN experiment uses a synthetic two-dimensional dataset. It is intended for understanding classification behaviour, not as a real-world application benchmark.
- The CNN experiment is limited to the two classes in the downloaded dataset and is trained for 10 epochs. Its real-world performance must be assessed on suitable unseen images.
- The Transformer is trained on one short sentence with a vocabulary of 13 tokens. Its generated text and evaluation metrics should be treated only as an educational demonstration, not as evidence of general language understanding.
- The notebooks do not show a common deployment pipeline or a shared application connecting the three models.

---

## Project Status

These are independent educational and experimental deep learning notebooks. They demonstrate core architectures and workflows for ANN classification, CNN-based image classification, and Transformer-based next-token prediction.
