# Conditional GAN (cGAN) for Image & Text Generation

A comprehensive implementation and comparative study of **Conditional Generative Adversarial Networks (cGANs)** built from scratch in **PyTorch** across two distinct data modalities: structured visual data (**Fashion-MNIST**) and sparse textual representations (**Emotions dataset**).

---

## 🏗️ Model Architectures & Training Setup

### 1. Image cGAN (Fashion-MNIST)
* **Generator ($G$):** Takes a 100-dimensional latent noise vector ($z \sim \mathcal{N}(0, 1)$) concatenated with a 10-dimensional learned class embedding. Uses `Linear` + `BatchNorm1d` + `LeakyReLU` layers (`256 → 512 → 1024 → 784`) with a final `Tanh` activation to output $28 \times 28$ images.
* **Discriminator ($D$):** Takes flattened $784$-pixel images concatenated with a 10-dimensional class embedding, passing through `Linear` + `LeakyReLU` + `Dropout(0.3)` layers (`512 → 256 → 1`) with a `Sigmoid` output.
* **Hyperparameters:** Trained for **20 epochs** (`batch_size = 128`) using **Binary Cross-Entropy (BCE) Loss** and **Adam** optimizer (`lr = 0.0002`, $\beta_1 = 0.5$, $\beta_2 = 0.999$).

### 2. Text cGAN (Emotions Dataset)
* **Architecture:** Adapted MLP-based conditional generator and discriminator operating on high-dimensional **Bag-of-Words (BoW)** vectors (`vocab_size = 5,000`) conditioned on 6 emotion embeddings (`embedding_dim = 16`).
* **Training:** Trained for **30 epochs** (`batch_size = 128`) using BCE Loss and Adam optimizer (`lr = 0.0002`, $\beta_1 = 0.5$).

### 3. Epoch-by-Epoch Evaluation & Monitoring Pipeline
* **Visual Progression Tracking:** After **every epoch**, a fixed latent noise vector ($z$) was passed across all 10 classes to generate a $10 \times 10$ evaluation grid, allowing direct visual inspection of convergence, sharpness, and intra-class diversity.
* **Quantitative Quality & Label Obedience Evaluation:** Trained an independent **CNN Evaluator (Classifier)** on real Fashion-MNIST test data (achieving **91.38% test accuracy**) to objectively measure whether the generated images actually match their conditioned class labels.

---

## 📊 Datasets & Preprocessing

| Modality | Dataset | Samples | Classes | Representation & Sparsity |
| :--- | :--- | :--- | :--- | :--- |
| **Images** | Fashion-MNIST | 60,000 train / 10,000 test | 10 balanced classes (6,000/class) | Normalized `[-1, 1]` pixel tensors (**49.79%** non-zero values) |
| **Text** | Emotions | 16,000 train / 2,000 test | 6 imbalanced classes (*Surprise*: 572 samples) | Bag-of-Words vectors (**99.31%** sparsity) |

---

## 🔍 Experimental Results & Key Findings

### 1. Image Generation (Fashion-MNIST) — High Fidelity & Label Obedience
* **Classifier-Based Evaluation Accuracy:** When evaluated by the pre-trained CNN classifier (91.38% baseline accuracy on real test images), the cGAN-generated samples achieved **82.10% label obedience accuracy** across all 10 apparel classes.
* **Balanced Adversarial Dynamics:** Maintained healthy competition between networks throughout all 20 epochs, converging smoothly around `D_loss ≈ 0.55–0.65` and `G_loss ≈ 0.85–1.10` without mode collapse.
* **Visual Quality:** Epoch-by-epoch test grids confirmed steady progression from random noise (Epoch 1) to crisp, diverse clothing items—including sneakers, ankle boots, trousers, bags, and coats—strictly adhering to their target labels.

### 2. Text Generation (Emotions Dataset) — Sparsity & Mode Collapse
* **Discriminator Dominance:** Due to extreme input sparsity (99.31%), the Discriminator easily distinguished real sparse BoW vectors from dense generator outputs. By **Epoch 6**, $D$ completely overpowered $G$ (`D_loss = 0.0296` vs. `G_loss = 10.21`).
* **Severe Mode Collapse:** Although the generator learned high-frequency corpus words (`"feel"`, `"feeling"`), it collapsed into outputting the exact same top tokens (`"buy feel feeling"`) regardless of the input emotion label.
* **Quantitative Obedience:** Achieved only **16.67% label obedience** across the 6 emotion classes—equivalent to pure random guessing ($1/6$).

---

## 🔮 Future Work

* **Dense Text Representations:** Replace sparse Bag-of-Words vectors with pre-trained **Word Embeddings** (e.g., GloVe, Word2Vec) and sequential architectures (**LSTM** / **Transformers**) to preserve word order and semantic context.
* **Enhanced Conditioning:** Adopt an **AC-GAN (Auxiliary Classifier GAN)** architecture to jointly classify class labels alongside real/fake predictions, penalizing mode collapse on imbalanced classes.

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Deep Learning & ML:** PyTorch, Torchvision, Scikit-learn
* **Data & Visualization:** NumPy, Pandas, Matplotlib

---

## 👥 Authors
* **Nouran Essam**
* **Nagham Wael**  
*Faculty of Computers and Artificial Intelligence — Cairo University*
