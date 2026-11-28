# Character-Level Language Models (Bigram & Trigram)

A PyTorch-based implementation of character-level language models that learn patterns from a dataset of names and generate new names character by character.

This project explores two approaches to predicting the next character in a sequence:
- **Bigram Model:** Predicts the next character using only the previous character.
- **Trigram Model:** Predicts the next character using the previous two characters.

Both models use neural networks, one-hot encoding, matrix multiplication, and gradient-based optimization to learn character transition probabilities.

## Project Structure

```text
.
├── bigram.py
├── trigram.py
├── names.txt
└── README.md
```

## Requirements

- Python 3.10+
- PyTorch

Install dependencies:

```bash
pip install torch
```

## Dataset

The models are trained on `names.txt`, a text file containing one name per line.

Each name is surrounded by special boundary characters (`.`) to indicate the beginning and end of a sequence.

For example:

```text
emma
olivia
liam
```

## 1. Bigram Model

The bigram model predicts the next character based on a single preceding character.

For example, given the sequence:

```text
e → m → m → a
```

The model learns transitions such as:

- `.` → `e`
- `e` → `m`
- `m` → `m`
- `m` → `a`
- `a` → `.`

### Architecture

- Input: One character represented using one-hot encoding (27 dimensions).
- Weight matrix: `27 × 27`.
- Output: 27 logits representing the possible next characters.
- Loss function: Cross-entropy.
- Optimization: Gradient descent using backpropagation.

### Training Process

1. Read the names dataset.
2. Build character-to-index (`stoi`) and index-to-character (`itos`) mappings.
3. Create input-target pairs from consecutive characters.
4. Convert inputs into one-hot encoded vectors.
5. Multiply the encoded inputs by the weight matrix to produce logits.
6. Calculate cross-entropy loss against the target characters.
7. Update weights using backpropagation and gradient descent.

### Generation

The model starts with the special start token (`.`), predicts the next character, and repeatedly uses the predicted character as the next input until it generates the end token (`.`).

## 2. Trigram Model

The trigram model extends the bigram model by considering the previous two characters when predicting the next character.

For example:

```text
e, m → m
m, m → a
m, a → .
```

This allows the model to learn more contextual character patterns than the bigram model.

### Architecture

- Input: Two characters, each represented using one-hot encoding (27 dimensions).
- Combined input: Flattened into a 54-dimensional vector.
- Weight matrix: `54 × 27`.
- Output: 27 logits representing the possible next characters.
- Loss function: Cross-entropy.
- Optimization: Gradient descent using backpropagation.

### Training Process

1. Read the names dataset.
2. Build character-to-index (`stoi`) and index-to-character (`itos`) mappings.
3. Add two start tokens and two end tokens (`..`) around each name.
4. Create input-target pairs using three consecutive characters.
5. One-hot encode both input characters.
6. Flatten the encoded vectors into a single 54-dimensional vector.
7. Multiply the input by the weight matrix to produce logits.
8. Calculate cross-entropy loss.
9. Update weights using backpropagation and gradient descent.

### Generation

The model starts with two start tokens (`..`), predicts the next character, and shifts its context window forward after every prediction.

For example:

```text
[., .] → e
[., e] → m
[e, m] → m
[m, m] → a
[m, a] → .
```

Generation stops when the model predicts the end token (`.`).

## Bigram vs Trigram

| Feature | Bigram | Trigram |
|---|---|---|
| Context | 1 previous character | 2 previous characters |
| Input dimensions | 27 | 54 |
| Weight matrix | 27 × 27 | 54 × 27 |
| Output dimensions | 27 | 27 |
| Context awareness | Limited | Greater |
| Model complexity | Lower | Higher |

## Key Concepts Explored

- Character-level language modeling
- Tokenization and vocabulary construction
- One-hot encoding
- Embedding-free neural network architectures
- Logits and probability distributions
- Softmax and cross-entropy loss
- Backpropagation
- Gradient descent
- Autoregressive text generation
- Context windows and sequence prediction

## Running the Project

Run the bigram model:

```bash
python bigram.py
```

Run the trigram model:

```bash
python trigram.py
```

Both scripts train their respective models and generate 10 sample names.

## Future Improvements

- Implement train/validation/test splits.
- Experiment with learning rates and training iterations.
- Add model evaluation using negative log-likelihood.
- Implement a multi-layer neural network.
- Experiment with learned character embeddings.
- Compare model performance across different context window sizes.

## Acknowledgements

Inspired by the foundational concepts of neural language modeling and character-level language models.
