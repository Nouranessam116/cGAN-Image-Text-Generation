# Conditional GAN (cGAN) for Image & Text Generation

Implementation and comparative analysis of **Conditional Generative Adversarial Networks (cGANs)** applied to two distinct data modalities: structured images (**Fashion-MNIST**) and sparse text representations (**Emotions dataset**).

---

## 📊 Datasets & Preprocessing

| Modality | Dataset | Classes | Distribution | Representation & Sparsity |
| :--- | :--- | :--- | :--- | :--- |
| **Images** | Fashion-MNIST | 10 classes | Balanced (6,000 samples/class) | Normalized pixel tensors (49.79% non-zero values) |
| **Text** | Emotions | 6 classes | Imbalanced (e.g., *Surprise* has only 572 samples) | Bag-of-Words (BoW) vectors (99.31% sparsity) |

---

## 🔍 Key Findings & Analytical Insights

* **Training Stability (Images vs. Text):** The cGAN trained smoothly on **Fashion-MNIST** due to balanced classes and dense spatial features. In contrast, training on the **Emotions** dataset proved significantly more challenging because of extreme sparsity (99.31%) and high vocabulary overlap across different emotion categories.
* **Text Generation Behavior:** While the text generator successfully activated high-frequency tokens (such as `"feel"` and `"feeling"`), it failed to produce coherent sentences or capture class-specific semantics—repeatedly outputting the exact same top tokens (`"buy feel feeling"`) regardless of the input emotion label.
* **Discriminator Dominance & Mode Collapse:** The text cGAN experienced severe mode collapse early in training. By Epoch 6, the Discriminator overpowered the Generator (`D_loss = 0.0296` vs. `G_loss = 10.21`), resulting in a **Label Obedience** score of just **16.67%** (equivalent to random guessing across 6 classes).

---

## 🚀 Proposed Architectural Improvements

1. **Dense Text Representations:** Replace sparse Bag-of-Words vectors with pre-trained **Word Embeddings** (e.g., GloVe, Word2Vec) or contextual embeddings.
2. **Sequential Modeling:** Utilize **LSTM/GRU** layers or **Transformer-based** architectures to capture word order and syntactic coherence.
3. **Stronger Conditioning:** Adopt **AC-GAN (Auxiliary Classifier GAN)** to penalize the generator when generated samples fail to match the target class label.

---

## 🛠️ Tech Stack
* **Language:** Python
* **Frameworks & Libraries:** PyTorch / TensorFlow, NumPy, Scikit-learn, Matplotlib

---

## 👥 Authors
* **Nouran Essam**
* **Nagham Wael**  
*Faculty of Computers and Artificial Intelligence — Cairo University*
