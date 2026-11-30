# Character-Level Language Models (Bigram, Trigram & MLP)

A PyTorch-based implementation of character-level language models that learn patterns from a dataset of names and generate new names character by character.

This project explores three approaches to predicting the next character in a sequence:
- **Bigram Model:** Predicts the next character using only the previous character.
- **Trigram Model:** Predicts the next character using the previous two characters.
- **MLP Model:** Predicts the next character using a fixed-length context window (3 characters) passed through a multi-layer perceptron with learned character embeddings.

All models use neural networks, matrix multiplication, and gradient-based optimization to learn character transition probabilities.

## Project Structure

```text
.
├── bigram.py
├── trigram.py
├── mlp.py
├── names.txt
├── model.pth          # Created by mlp.py after training (checkpoint)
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

## 3. MLP Model (`mlp.py`)

The MLP model is a multi-layer perceptron that predicts the next character using a fixed-size context window of the previous **3 characters** (`block_size = 3`). Unlike the bigram and trigram models, it uses a **learned character embedding** layer and a **hidden layer with tanh activation**.

### Architecture

| Component | Shape | Description |
|---|---|---|
| Embedding table `C` | `27 × 30` | Lookup table mapping each character index to a 30-dimensional vector |
| Hidden layer | `(30 × 3) × 500` | `90 → 500` fully connected layer |
| Hidden activation | — | `tanh` |
| Output layer | `500 × 27` | Maps hidden activations to 27 logits |
| Output bias | `27` | Bias for the output logits |

- **Context:** 3 previous characters (`block_size = 3`)
- **Input representation:** Each character is looked up in the embedding table `C`, producing a 30-dim vector. The 3 vectors are flattened into a 90-dim input.
- **Hidden:** `tanh(embedding_flat @ hidden_layer + bias)`
- **Logits:** `hidden @ w2 + b2`
- **Loss:** Cross-entropy against the target character index
- **Optimization:** Manual gradient descent (no optimizer object), two-phase learning rate schedule

### Training Process

1. Read `names.txt` and build `stoi` / `itos` mappings (`.` maps to index 0).
2. Shuffle the word list with a fixed random seed (`20004`).
3. Split into train / dev / test sets: **80% / 10% / 10%**.
4. Build input-target pairs using `block_size = 3` context windows.
5. If `model.pth` exists, load the saved checkpoint (`embedding_layer`, `hidden_layer`, `bias`, `weight`, `bias_2`). Otherwise initialize parameters randomly.
6. Train for **100,000 steps** with learning rate `0.1`, then **50,000 steps** with learning rate `0.01`.
7. Evaluate loss on the dev and test sets.
8. Save trained parameters to `model.pth`.

### Generation

After training (or loading a checkpoint), the model generates names autoregressively:

1. Start with a context of three start tokens: `[0, 0, 0]`.
2. Look up embeddings, pass through the network, apply `softmax` to get a probability distribution over the 27 characters.
3. Sample the next character using `torch.multinomial`.
4. Shift the context window forward (`context = context[1:] + [ix]`).
5. Repeat until the end token (`.` / index `0`) is sampled.

Example output (sampled names):

```text
lis.
maiyah.
codneyaltervin.
raphizaylah.
moj.
saoda.
shuihek.
naimuloah.
hen.
niama.
abran.
akile.
vald.
tychaun.
rip.
ixcl.
mire.
eev.
abelle.
ena.
...
```

### Running

```bash
python mlp.py
```

On the first run, the script trains the model and saves `model.pth`. Subsequent runs load the checkpoint and skip training, going straight to name generation.

## Model Comparison

| Feature | Bigram | Trigram | MLP |
|---|---|---|---|
| Context | 1 previous character | 2 previous characters | 3 previous characters |
| Input representation | One-hot (27-dim) | One-hot, flattened (54-dim) | Learned embeddings, flattened (90-dim) |
| Hidden layer | None | None | `tanh`, 500 units |
| Weight matrix | `27 × 27` | `54 × 27` | `90 × 500`, `500 × 27` |
| Output dimensions | 27 | 27 | 27 |
| Train/dev/test split | No | No | Yes (80/10/10) |
| Checkpointing | No | No | Yes (`model.pth`) |
| Model complexity | Lowest | Low | Higher |

## Key Concepts Explored

- Character-level language modeling
- Tokenization and vocabulary construction
- One-hot encoding vs. learned embeddings
- Embedding lookup tables
- Multi-layer perceptron (MLP) architecture
- `tanh` activation
- Logits and probability distributions
- Softmax and cross-entropy loss
- Backpropagation
- Gradient descent
- Learning rate schedules
- Train/validation/test splits
- Model checkpointing and restoration
- Autoregressive text generation
- Context windows and sequence prediction
- Sampling from categorical distributions with `torch.multinomial`

## Running the Project

Run the bigram model:

```bash
python bigram.py
```

Run the trigram model:

```bash
python trigram.py
```

Run the MLP model:

```bash
python mlp.py
```

The bigram and trigram scripts generate 10 sample names. The MLP script generates 20 sample names.

## Acknowledgements

Inspired by the foundational concepts of neural language modeling and character-level language models.