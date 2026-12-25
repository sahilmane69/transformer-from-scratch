# Transformer from Scratch — Language Translator

Build an English-to-French neural machine translation model from scratch using PyTorch, based on the encoder-decoder architecture introduced in *Attention Is All You Need* (2017).

The goal is not just to translate sentences, but to understand how a Transformer learns relationships between words, represents context and generates text one token at a time.

## What we are building

```text
Input  : I love machine learning.
Output : J'aime l'apprentissage automatique.
```

The example above is the desired output, not a measured prediction from a trained model.

We will implement the core Transformer components ourselves using PyTorch tensors and basic layers — no pretrained model, `nn.Transformer` or `nn.MultiheadAttention`.

## Tech Stack

- **Python** — development
- **PyTorch** — tensors, autograd and model training
- **NumPy** — numerical operations (optional)
- **SentencePiece** — subword tokenization
- **Matplotlib** — loss curves and attention heatmaps
- **SacreBLEU** — translation evaluation
- **Google Colab / Jupyter Notebook** — experimentation and GPU training

## 1. How a Transformer translates a sentence

```mermaid
flowchart TD
    A["English sentence"] --> B["Tokenizer + embeddings"]
    B --> C["Positional encoding"]
    C --> D["Transformer encoder"]
    D --> E["Context representations"]
    F["French tokens generated so far"] --> G["Embeddings + positional encoding"]
    G --> H["Masked self-attention"]
    H --> I["Cross-attention"]
    E --> I
    I --> J["Feed-forward network"]
    J --> K["Linear projection + next-token probabilities"]
    K --> L["Next French token"]
    L -. "Repeat until EOS" .-> F
```

The encoder reads the entire English sentence. The decoder uses the encoder's context and its own previous tokens to predict the next French token.

For example, when generating the French translation of **I love you**:

| Decoder input | Expected next token |
| --- | --- |
| BOS | Je |
| BOS Je | t'aime |
| BOS Je t'aime | EOS |

This is a conceptual word-level example. Real subword tokenization may split these words differently.

## 2. Understand the core components

### Tokenization and embeddings

A model cannot understand raw text directly. We convert text into tokens, map them to integer IDs and turn those IDs into trainable vectors.

```text
"I love you" -> ["I", "love", "you"] -> [12, 45, 31]
              -> embedding vectors
```

Reserve special tokens: PAD (padding), BOS (beginning), EOS (end), and UNK (unknown). Train the tokenizer on training text only.

### Positional encoding

Attention alone does not encode word order. Positional encoding adds information about where a token appears in a sequence.

For example, "dog bites man" and "man bites dog" contain the same words but mean different things.

Use sinusoidal positional encoding, added to the token embeddings:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Here, `pos` is the token position and `i` identifies a pair of embedding dimensions.

### Self-attention

Self-attention allows each token to look at other tokens and decide which information matters.

Every token is projected into three vectors:

- **Query (Q):** What information am I looking for?
- **Key (K):** What information do I represent?
- **Value (V):** What information should I actually pass forward?

For example, the token "it" in "The robot stopped because it lost power" may attend to "robot" to capture context.

```text
Attention(Q, K, V) = softmax(QKᵀ / sqrt(d_k)) V
```

Here is the core operation we will implement ourselves:

```python
import math
import torch

def scaled_dot_product_attention(q, k, v, blocked=None):
    # q, k, v: [batch, heads, sequence, head_dim]
    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(q.size(-1))

    if blocked is not None:
        scores = scores.masked_fill(blocked, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights
```

The boolean mask uses True for blocked positions; make sure each query has at least one valid key before applying softmax.

### Multi-head attention

Instead of calculating attention only once, we split the projected Q, K and V vectors into multiple heads, perform attention in parallel, concatenate the outputs and apply a final linear projection.

Different heads can learn different relationships, such as word order and contextual dependencies.

### Encoder and decoder

| Encoder layer | Decoder layer |
| --- | --- |
| Self-attention | Masked self-attention |
| Residual connection + LayerNorm | Residual connection + LayerNorm |
| Feed-forward network | Cross-attention with encoder output |
| Residual connection + LayerNorm | Residual connection + LayerNorm |
| | Feed-forward network + residual + LayerNorm |

Use dropout during training. The feed-forward network applies two linear transformations with a nonlinear activation to each token independently.

Cross-attention uses queries from the decoder and keys/values from the encoder. That is how the decoder incorporates information from the original English sentence.

### Attention masks

- **Padding mask:** prevents attention to PAD tokens.
- **Causal mask:** prevents the decoder from seeing future target tokens during training.

```python
def causal_mask(length, device):
    return torch.ones(
        length, length, dtype=torch.bool, device=device
    ).triu(diagonal=1)
```

Combine the decoder causal and target key-padding masks using logical OR. For cross-attention, use the source key-padding mask.

## 3. Project structure

```text
transformer-translator/
├── data/                 # Parallel English-French sentences
├── notebooks/
│   └── experiment.ipynb
├── src/
│   ├── dataset.py        # Tokenization, batching, padding
│   ├── attention.py      # Scaled dot-product and multi-head attention
│   ├── model.py          # Encoder, decoder and Transformer
│   ├── train.py          # Training and validation
│   └── translate.py      # Inference
├── checkpoints/          # Trained model weights and tokenizer
├── assets/               # Loss curves and attention heatmaps
├── requirements.txt
└── README.md
```

## 4. Implementation roadmap

### Phase 1 — Prepare the dataset

Start with a small English-French parallel corpus (e.g. a subset of Tatoeba sentence pairs). Store one aligned sentence pair per row.

```text
English                 French
Hello                   Bonjour
How are you?            Comment vas-tu ?
I love you              Je t'aime
```

- Clean and deduplicate pairs, then split into training, validation and test sets.
- Train a tokenizer on the training set and save its vocabulary.
- Encode both languages, add BOS/EOS, pad to batch length and create a PyTorch DataLoader.
- Verify a single batch before moving forward.

### Phase 2 — Implement attention

Build scaled dot-product attention and multi-head attention using `nn.Linear`, tensor reshaping and matrix multiplication.

Start with dummy tensors and check their dimensions.

```text
Input embeddings : [B, T, 128]
Q, K, V          : [B, 4, T, 32]
Attention scores : [B, 4, T, T]
Combined output  : [B, T, 128]
```

B = batch size, T = sequence length. Visualize the attention weights to understand which tokens attend to each other.

### Phase 3 — Build the Transformer

Implement in this order:

1. Token embeddings and sinusoidal positional encoding
2. Multi-head attention
3. Feed-forward network
4. Encoder block and encoder stack
5. Decoder block and decoder stack
6. Output projection to the target vocabulary

Start with a small, Colab-friendly configuration:

| Hyperparameter | Starting value |
| --- | ---: |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Encoder / decoder layers | 2 each |
| Feed-forward dimension | 512 |
| Max sequence length | 64 |
| Dropout | 0.1 |
| Batch size | 32 |
| Adam learning rate | 0.0003 |

These are initial choices, not the original paper's full-size configuration. Adjust to the dataset and available memory.

### Phase 4 — Train the model

Use teacher forcing: feed the correct previous target tokens to the decoder and train it to predict the next token.

```text
Target:         [BOS, Je, t'aime, EOS]
Decoder input:  [BOS, Je, t'aime]
Labels:         [Je, t'aime, EOS]
```

Core training loop, after implementing the model and DataLoader:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
criterion = torch.nn.CrossEntropyLoss(ignore_index=pad_id)

model.train()

for src, tgt in train_loader:
    src, tgt = src.to(device), tgt.to(device)
    decoder_input = tgt[:, :-1]
    labels = tgt[:, 1:]

    # forward() builds padding and causal masks internally.
    # logits shape: [batch, target_length, target_vocab_size]
    optimizer.zero_grad()
    logits = model(src, decoder_input)

    loss = criterion(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1)
    )
    loss.backward()
    optimizer.step()
```

Repeat across epochs, calculate validation loss with `model.eval()` and `torch.no_grad()`, and save the best checkpoint. First try overfitting a tiny batch to check that the implementation can learn.

### Phase 5 — Translate unseen sentences

During inference, the target translation is not available.

1. Tokenize and encode the English sentence.
2. Start the decoder with BOS.
3. Predict the next token using the model's output logits and greedy argmax.
4. Append the predicted token to the decoder input.
5. Repeat until EOS or the maximum length.
6. Decode the generated IDs back into French text.

Run inference in evaluation mode with no gradients. Add beam search later as an improvement.

### Phase 6 — Evaluate and visualize

- Plot training and validation loss.
- Calculate corpus BLEU using SacreBLEU on unseen test translations.
- Compare predictions against reference translations.
- Visualize encoder self-attention and decoder cross-attention heatmaps.
- Record the dataset size, model configuration, training time and actual results.

## 5. Setup

```bash
pip install torch numpy sentencepiece matplotlib sacrebleu
```

Start in Google Colab with the GPU runtime enabled, or use a local Python environment. Build and test each component before combining everything into the final model.

## What you will learn

- NLP preprocessing and subword tokenization
- Q, K, V and scaled dot-product attention
- Multi-head attention and attention masking
- Positional encoding, residual connections and LayerNorm
- Encoder-decoder architecture and cross-attention
- Teacher forcing, cross-entropy loss and autoregressive generation
- Model training, evaluation and debugging with PyTorch

## Future improvements

- Beam search decoding
- Compare model quality with a pretrained translation baseline
- Experiment with different numbers of layers and attention heads
- Add a simple Streamlit translation interface with interactive attention heatmaps

## Reference

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the original Transformer paper.

