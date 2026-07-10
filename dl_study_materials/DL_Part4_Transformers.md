# 🧠 Deep Learning — Complete Study Material (2026 Edition)
# PART 4 — Attention & Transformers

> **Chapter Goal:** This is arguably THE most important chapter in the entire Data Science curriculum. Every modern AI system you've heard of — ChatGPT, Claude, Gemini, BERT-based search — is built on the Transformer architecture covered here. Master this deeply; the GenAI course builds ENTIRELY on this foundation.

---

# 🗺️ Chapter Roadmap

```
4.1  The Attention Mechanism: Intuition
4.2  Self-Attention (Scaled Dot-Product)
4.3  Multi-Head Attention
4.4  Positional Encoding
4.5  The Transformer Architecture
4.6  BERT (Bidirectional Encoder)
4.7  GPT (Autoregressive Decoder)
4.8  Vision Transformer (ViT)
4.9  Building a Transformer from Scratch
```

---

# 4.1 — The Attention Mechanism: Intuition

---

## 💡 Recap — The Problem We're Solving

At the end of Part 3.6, we identified the **fixed-size bottleneck problem**: an Encoder-Decoder model compresses an ENTIRE input sequence into ONE fixed-size vector, losing information for long sequences.

## 💡 Intuition — How YOU Actually Translate a Sentence

```
When a HUMAN translator translates "मुझे भारत बहुत पसंद है" to
English, they DON'T read the whole sentence, memorize a single
"summary," and then write the translation blind.

Instead, when writing EACH English word, they LOOK BACK at the
SPECIFIC relevant Hindi word(s):

Writing "I":     glance back at "मुझे"
Writing "love":  glance back at "पसंद"  
Writing "India": glance back at "भारत"
Writing "very much": glance back at "बहुत"

For EACH output word, DIFFERENT parts of the input become
relevant — the translator dynamically "ATTENDS TO" different
parts of the source sentence as needed.

THIS is EXACTLY what the Attention Mechanism does — instead of
one fixed summary, the model learns to dynamically focus on the
MOST RELEVANT parts of the input for each part of the output.
```

---

## 📖 Formal Definition

> **Attention** is a mechanism that allows a model to dynamically weight the importance of different parts of the input when producing each part of the output, rather than relying on a single fixed-size summary.

```
VISUAL — ATTENTION WEIGHTS (translating "मुझे भारत पसंद है" → "I love India"):

Generating "love":
   मुझे    भारत    पसंद    है
   0.05    0.10    0.80    0.05    ← ATTENTION WEIGHTS
                     ↑
              Model "attends to" पसंद (meaning "like/love")
              MOST STRONGLY when generating "love"

Generating "India":
   मुझे    भारत    पसंद    है
   0.05    0.85    0.05    0.05    ← Different weights!
            ↑
     Model attends to भारत MOST STRONGLY when generating "India"

Each attention weight is a NUMBER between 0 and 1, and ALL
weights for a given output position SUM TO 1 (it's literally
a PROBABILITY DISTRIBUTION — computed via SOFTMAX, exactly as
covered in Statistics Course Part 10.1!)
```

---

# 4.2 — Self-Attention (Scaled Dot-Product)

---

## 💡 Intuition — Query, Key, Value (The Library Analogy)

```
Imagine searching in a LIBRARY:

QUERY (Q):  "What am I LOOKING FOR right now?"
            (e.g., you're searching for "books about India's economy")

KEY (K):    "What is EACH BOOK ABOUT?" (a searchable label/summary
            for every book on the shelf)

VALUE (V):  "The ACTUAL CONTENT of each book" (what you get if
            that book turns out to be relevant)

PROCESS:
1. Compare your QUERY against EVERY book's KEY
   (how well does this book's topic MATCH what I'm looking for?)
2. Books with a BETTER match get assigned HIGHER relevance scores
3. Retrieve a WEIGHTED COMBINATION of VALUES, weighted by
   these relevance scores (mostly from highly-relevant books,
   a little from moderately relevant ones, almost nothing from
   irrelevant ones)

SELF-ATTENTION applies this EXACT process, but each word in a
sentence acts as BOTH the searcher (Query) AND a searchable
item (Key/Value) — every word "looks up" how relevant EVERY
OTHER word (including itself) is to understanding its own meaning.
```

---

## 📖 Why "Self"-Attention? — Words Understanding Each Other

```
Consider: "The animal didn't cross the street because it was too tired"

What does "it" refer to? "The animal" or "the street"?

A HUMAN instantly knows "it" = "the animal" (streets don't get
tired!). Self-Attention allows the word "it" to "look at" EVERY
other word in the SAME sentence and learn that it should
STRONGLY ATTEND TO "animal" (high relevance) and WEAKLY attend
to "street" (low relevance) — building a representation of "it"
that's INFORMED by its true referent.

This happens for EVERY word simultaneously, with respect to
EVERY OTHER word — hence "SELF"-attention (words attending to
other words WITHIN THE SAME sequence).
```

---

## 📐 The Scaled Dot-Product Attention Formula

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

| Symbol | Meaning |
|--------|---------|
| Q | Query matrix — "what am I looking for" (shape: seq_len × d_k) |
| K | Key matrix — "what does each position offer" (shape: seq_len × d_k) |
| V | Value matrix — "actual content of each position" (shape: seq_len × d_v) |
| QKᵀ | Dot product between every Query and every Key — computes RAW similarity/relevance scores |
| d_k | Dimension of the Key vectors (used for scaling) |
| √d_k | Scaling factor — CRITICAL for training stability (explained below) |
| softmax | Converts raw scores into a probability distribution (Statistics Course Part 10.1) |

---

## 🧮 Complete Worked Example — Attention By Hand

```
Simplified example: 3 words, embedding dimension = 2

Word embeddings (already computed, simplified for illustration):
"I"     = [1, 0]
"love"  = [0, 1]
"India" = [1, 1]

STEP 1: Compute Q, K, V using LEARNED weight matrices
(For simplicity, assume Q=K=V=original embeddings in this toy example
 — in reality, these are LEARNED linear projections: Q=XW_Q, K=XW_K, V=XW_V)

Q = K = V = [[1,0],    ← "I"
             [0,1],    ← "love"
             [1,1]]    ← "India"

STEP 2: Compute QKᵀ (dot product of EVERY query with EVERY key)

QKᵀ = [[1,0],    [[1,0,1],     [[1×1+0×0,  1×0+0×1,  1×1+0×1],
       [0,1],  ×  [0,1,1]]  =   [0×1+1×0,  0×0+1×1,  0×1+1×1],
       [1,1]]                   [1×1+1×0,  1×0+1×1,  1×1+1×1]]

     = [[1, 0, 1],
        [0, 1, 1],
        [1, 1, 2]]

STEP 3: Scale by √d_k (here d_k=2, so √2≈1.414)

Scaled = [[0.71, 0,    0.71],
          [0,    0.71, 0.71],
          [0.71, 0.71, 1.41]]

STEP 4: Apply Softmax to EACH ROW (converts to probability distribution)

Row 1 ("I" attending to all words):
softmax([0.71, 0, 0.71]) ≈ [0.39, 0.20, 0.39]
"I" attends roughly EQUALLY to itself and "India", less to "love"

Row 3 ("India" attending to all words):
softmax([0.71, 0.71, 1.41]) ≈ [0.28, 0.28, 0.44]
"India" attends most to ITSELF, equally to "I" and "love"

STEP 5: Multiply attention weights by V to get FINAL output

Output for "I" = 0.39×[1,0] + 0.20×[0,1] + 0.39×[1,1]
              = [0.39,0] + [0,0.20] + [0.39,0.39]
              = [0.78, 0.59]

This NEW vector [0.78, 0.59] is "I"'s updated representation —
now INFORMED by its relevance-weighted relationship to EVERY
other word in the sentence, not just its original isolated embedding!
```

---

## 💡 Why Scale by √d_k? — A Critical Detail

```
WITHOUT SCALING: As d_k (embedding dimension) grows LARGE
(modern models use d_k=64 to 128+ per head), the DOT PRODUCTS
QKᵀ tend to grow LARGE in magnitude too (summing more terms).

LARGE values fed into SOFTMAX push it toward EXTREME outputs
(very close to 0 or 1 for different positions) — this creates
EXTREMELY SMALL GRADIENTS during backpropagation (similar to
the Sigmoid saturation problem from Part 1.2!), making training
UNSTABLE and SLOW.

DIVIDING BY √d_k keeps the dot products at a REASONABLE scale
REGARDLESS of dimension size, keeping softmax in a "healthy"
region with meaningful gradients — a small but CRUCIAL detail
for training Transformers successfully.
```

---

## 🐍 Python: Self-Attention From Scratch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        # LEARNED linear projections for Q, K, V
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, x):
        # x shape: (batch_size, seq_len, embed_dim)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Compute attention scores: QK^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.embed_dim)

        # Apply softmax to get attention WEIGHTS (probability distribution)
        attention_weights = F.softmax(scores, dim=-1)

        # Weighted sum of values
        output = torch.matmul(attention_weights, V)

        return output, attention_weights

# Test
x = torch.rand(1, 3, 8)  # 1 sentence, 3 words, 8-dim embeddings
self_attn = SelfAttention(embed_dim=8)
output, weights = self_attn(x)

print(f"Output shape: {output.shape}")           # (1, 3, 8)
print(f"Attention weights shape: {weights.shape}")  # (1, 3, 3)
print(f"Attention weights (each row sums to 1):\n{weights[0]}")
```

---

# 4.3 — Multi-Head Attention

---

## 💡 Intuition — Multiple "Perspectives" Simultaneously

```
A SINGLE attention mechanism learns ONE way of relating words
to each other. But language has MULTIPLE types of relationships
that matter SIMULTANEOUSLY:

"The cat sat on the mat because it was warm"

Perspective 1 (Head 1): SYNTACTIC relationships
  ("it" relates grammatically to "cat" — subject reference)

Perspective 2 (Head 2): SEMANTIC/causal relationships
  ("warm" relates to "sat" — WHY the action happened)

Perspective 3 (Head 3): Positional/local relationships
  ("the" relates strongly to immediately adjacent nouns)

MULTI-HEAD ATTENTION runs SEVERAL attention mechanisms IN
PARALLEL, each with its OWN learned Q, K, V projections,
allowing the model to capture MULTIPLE types of relationships
SIMULTANEOUSLY — then combines all these "perspectives" together.
```

---

## 📐 Multi-Head Attention Formula

$$\text{MultiHead}(Q,K,V) = \text{Concat}(head_1, ..., head_h)W^O$$

$$head_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

```
VISUAL:

Input Embeddings
       │
       ├────────┬────────┬────────┐
       ↓        ↓        ↓        ↓
   [Head 1] [Head 2] [Head 3] [Head 4]   ← EACH head has its OWN
   Attention Attention Attention Attention   learned Q,K,V projections,
       │        │        │        │        computing attention
       └────────┴────────┴────────┘        INDEPENDENTLY
                 │
            [Concatenate all heads' outputs]
                 │
            [Linear projection W^O]
                 │
              Final Output

Typical configuration: 8 or 16 heads, each with dimension
d_model/num_heads (e.g., d_model=512, 8 heads → each head
has dimension 64)
```

## 🐍 Python: Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.W_o = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape to separate heads: (batch, seq_len, num_heads, head_dim)
        # then transpose to: (batch, num_heads, seq_len, head_dim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention computed INDEPENDENTLY for each head
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attention_weights, V)

        # Concatenate heads back together
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, embed_dim)

        # Final linear projection
        output = self.W_o(attn_output)
        return output

# Test
mha = MultiHeadAttention(embed_dim=512, num_heads=8)
x = torch.rand(2, 10, 512)  # batch=2, seq_len=10, embed_dim=512
output = mha(x)
print(f"Output shape: {output.shape}")  # torch.Size([2, 10, 512])

# ── PyTorch also provides a built-in implementation ──────────────
mha_builtin = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
output_builtin, weights = mha_builtin(x, x, x)  # Q, K, V all from x (self-attention)
```

---

# 4.4 — Positional Encoding

---

## 💡 Intuition — Attention Has No Sense of Order!

```
🚨 CRITICAL PROBLEM: Look CAREFULLY at the attention formula —
it computes relationships based ONLY on the CONTENT of Q, K, V.

If you SHUFFLED the words in a sentence, Self-Attention would
compute the EXACT SAME relevance scores for the SAME pairs of
words — it has NO built-in concept of "word 1 comes BEFORE word 2"!

"Dog bites man" and "Man bites dog" would be treated as
containing the EXACT SAME set of relationships by attention alone
— completely losing this CRITICAL ordering information!

(Contrast with RNN/LSTM, Part 3 — sequential processing
INHERENTLY encodes order, since word 2 is processed AFTER
word 1, naturally.)

SOLUTION: Explicitly ADD positional information to each word's
embedding BEFORE feeding it into the attention mechanism.
```

---

## 📐 Sinusoidal Positional Encoding (Original Transformer Paper)

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

| Symbol | Meaning |
|--------|---------|
| pos | Position of the word in the sequence (0, 1, 2, ...) |
| i | Dimension index within the embedding |
| d_model | Total embedding dimension |

```
WHY SINE/COSINE WAVES OF DIFFERENT FREQUENCIES?

Each dimension of the positional encoding oscillates at a
DIFFERENT frequency — creating a UNIQUE "fingerprint" pattern
for each position that the model can learn to recognize and
use to infer RELATIVE distances between positions.

This positional encoding is simply ADDED to the word embeddings:

Final Input = Word_Embedding + Positional_Encoding

VISUAL (simplified — different dimensions oscillate at different rates):

Position: 0    1    2    3    4    5    ...
Dim 1:    0.0  0.84 0.91 0.14 -0.76 -0.96  (fast oscillation)
Dim 2:    0.0  0.54 0.42 -0.99 -0.15 0.75  (slower oscillation)
...
```

```python
import torch
import math

def positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1).float()

    div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                          -(math.log(10000.0) / d_model))

    pe[:, 0::2] = torch.sin(position * div_term)  # even dimensions
    pe[:, 1::2] = torch.cos(position * div_term)  # odd dimensions

    return pe

pe = positional_encoding(seq_len=50, d_model=128)
print(f"Positional encoding shape: {pe.shape}")  # torch.Size([50, 128])

# Visualize
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.imshow(pe.numpy(), cmap='RdBu', aspect='auto')
plt.xlabel('Embedding Dimension')
plt.ylabel('Position in Sequence')
plt.title('Positional Encoding Pattern')
plt.colorbar()
plt.show()
```

```
📌 NOTE: Modern LLMs (GenAI Course) often use IMPROVED positional
encoding schemes like RoPE (Rotary Position Embedding) or ALiBi,
which handle LONG sequences and RELATIVE positions more
effectively than the original sinusoidal approach — but the
CORE PROBLEM they solve (injecting order information into an
otherwise order-blind attention mechanism) remains identical.
```

---

# 4.5 — The Transformer Architecture

---

## 📖 The Complete Picture — "Attention Is All You Need" (2017)

```
                    OUTPUT PROBABILITIES
                           ↑
                        [Softmax]
                           ↑
                    [Linear Layer]
                           ↑
              ┌────────────────────────┐
              │   DECODER (× N blocks)  │
              │  ┌──────────────────┐  │
              │  │ Feed Forward      │  │
              │  ├──────────────────┤  │
              │  │ Add & LayerNorm   │  │
              │  ├──────────────────┤  │
              │  │ Cross-Attention   │←─┼──── (attends to Encoder output!)
              │  ├──────────────────┤  │
              │  │ Add & LayerNorm   │  │
              │  ├──────────────────┤  │
              │  │ Masked Self-Attn  │  │
              │  └──────────────────┘  │
              └────────────────────────┘
                           ↑
                  [+ Positional Encoding]
                           ↑
                   Output Embeddings (shifted right)

              ┌────────────────────────┐
              │   ENCODER (× N blocks)  │
              │  ┌──────────────────┐  │
              │  │ Feed Forward      │  │
              │  ├──────────────────┤  │
              │  │ Add & LayerNorm   │  │
              │  ├──────────────────┤  │
              │  │ Self-Attention    │  │
              │  └──────────────────┘  │
              └────────────────────────┘
                           ↑
                  [+ Positional Encoding]
                           ↑
                    Input Embeddings
```

---

## 📖 The Encoder Block — Complete Breakdown

```python
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)   # Part 1.9 — LayerNorm!
        self.dropout1 = nn.Dropout(dropout)     # Part 1.10 — Dropout!

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),                           # Part 1.2 — GELU!
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # ── Self-Attention with RESIDUAL CONNECTION (Part 2.4, ResNet!) ──
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout1(attn_output))  # "Add & Norm"

        # ── Feed-Forward Network with RESIDUAL CONNECTION ────────────
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))    # "Add & Norm"

        return x
```

```
🎯 NOTICE: This ONE block combines NEARLY EVERY major concept
from this ENTIRE Deep Learning course so far:

✅ Multi-Head Self-Attention (Sections 4.2-4.3)
✅ Residual/Skip Connections (Part 2.4, ResNet!)
✅ Layer Normalization (Part 1.9)
✅ Dropout (Part 1.10)
✅ GELU Activation (Part 1.2)
✅ Feed-Forward MLP layers (Part 1.3)

The Transformer isn't a COMPLETELY new set of ideas — it's a
BRILLIANT COMBINATION of concepts you've ALREADY mastered,
arranged in a specific, highly effective architecture!
```

---

## 📖 Encoder vs Decoder — Key Differences

```
ENCODER:
- Uses REGULAR self-attention — EVERY word can attend to
  EVERY OTHER word (including FUTURE words) — BIDIRECTIONAL context
- Used for: understanding/encoding a COMPLETE input (BERT, Section 4.6)

DECODER:
- Uses MASKED self-attention — each word can ONLY attend to
  PREVIOUS words (not future ones!) — this enforces the
  AUTOREGRESSIVE generation property (can't "cheat" by looking
  ahead at words not yet generated)
- Also uses CROSS-ATTENTION — attends to the ENCODER's output
  (this is how the decoder "looks back" at the input, solving
  the Part 3.6 bottleneck problem!)
- Used for: GENERATING text one token at a time (GPT, Section 4.7)
```

```
MASKED SELF-ATTENTION VISUALIZATION:

Generating: "I"  "love"  "India"

When processing "love", it can ONLY attend to "I" and "love"
itself — NOT "India" (which hasn't been generated yet)!

Attention Mask (✓ = allowed, ✗ = masked/blocked):
           I    love   India
    I      ✓     ✗      ✗
    love   ✓     ✓      ✗
    India  ✓     ✓      ✓

This LOWER-TRIANGULAR mask pattern ensures the model can NEVER
"peek" at future tokens during training — critical for the
autoregressive generation used in GPT-style models (GenAI Course)!
```

---

# 4.6 — BERT (Bidirectional Encoder)

---

## 💡 Intuition — Deep Understanding Through Bidirectional Context

```
BERT (Bidirectional Encoder Representations from Transformers,
2018) uses ONLY the ENCODER portion of the Transformer.

KEY INSIGHT: Since BERT doesn't need to GENERATE text sequentially
(it's for UNDERSTANDING, not generating), it can use FULL
bidirectional context — EVERY word sees EVERY other word,
including FUTURE words in the sentence (unlike GPT's masked
decoder approach).
```

---

## 📖 Training BERT — Masked Language Modeling (MLM)

```
BERT is trained by RANDOMLY MASKING ~15% of words in a sentence,
then asking the model to PREDICT the masked words using BOTH
left AND right context:

Original: "The cat sat on the mat because it was tired"
Masked:   "The cat sat on the [MASK] because it was tired"

Model must predict "[MASK]" = "mat", using context from BOTH
directions: "The cat sat on the ___" (left) AND
"___ because it was tired" (right)

This BIDIRECTIONAL training is IMPOSSIBLE for GPT-style decoders
(which can only see LEFT/previous context) — it's BERT's key
differentiator and strength for UNDERSTANDING tasks.
```

## 🌍 What BERT Is Used For

```
✅ Sentiment analysis, text classification
✅ Named Entity Recognition (identifying names, places, organizations)
✅ Question Answering (finding answer spans within a passage)
✅ Search engines (Google Search has used BERT since 2019 to
   better understand query intent)
✅ Semantic similarity / embeddings for retrieval (foundational
   for RAG systems — GenAI Course Part 4!)

❌ NOT used for open-ended TEXT GENERATION (that's GPT's domain —
   BERT's bidirectional nature makes autoregressive generation
   impossible/nonsensical)
```

```python
from transformers import BertTokenizer, BertModel  # Hugging Face — GenAI Course Part 7!

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

text = "India has the world's largest population."
inputs = tokenizer(text, return_tensors='pt')
outputs = model(**inputs)

# outputs.last_hidden_state contains rich, CONTEXTUAL embeddings
# for EVERY token — used for downstream classification, similarity, etc.
print(f"Output shape: {outputs.last_hidden_state.shape}")
```

---

# 4.7 — GPT (Autoregressive Decoder)

---

## 💡 Intuition — Predicting the Next Word, Over and Over

```
GPT (Generative Pre-trained Transformer) uses ONLY the DECODER
portion (with masked self-attention, NO cross-attention needed
since there's no separate "encoder input" — it's a pure
"decoder-only" architecture).

CORE TRAINING OBJECTIVE — extremely simple, remarkably powerful:
"Given all previous words, predict the NEXT word"

P(w_t | w_1, w_2, ..., w_{t-1})

This is EXACTLY the language model formulation introduced in
Statistics Course Part 10.1! GPT is trained on this single
objective across MASSIVE amounts of text — and this simple
objective, at sufficient SCALE, gives rise to remarkably
sophisticated language understanding and generation capabilities.
```

---

## 📖 Autoregressive Generation Process

```
GENERATING TEXT WORD-BY-WORD:

Prompt: "India is famous for"

Step 1: Model predicts probability distribution over next word
        P(next | "India is famous for") 
        → sample/select "its" (highest probability)

Step 2: Feed EXTENDED sequence back in:
        P(next | "India is famous for its")
        → sample "diverse"

Step 3: P(next | "India is famous for its diverse")
        → sample "culture"

... continues, EACH new word becomes part of the context for
predicting the NEXT word — this is EXACTLY the "autoregressive"
process, and EXACTLY the sampling methods (temperature, top-k,
top-p) covered in Statistics Course Part 10.1!
```

## 🌍 GPT-Family Applications

```
✅ Open-ended text generation, chatbots (ChatGPT, Claude — GenAI Course)
✅ Code generation (GitHub Copilot)
✅ Creative writing, summarization, translation
✅ THE foundation for essentially ALL modern LLMs

The ENTIRE GenAI Course builds on this decoder-only architecture
— understanding autoregressive generation HERE is DIRECTLY
preparing you for that course.
```

```python
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

prompt = "India is famous for"
inputs = tokenizer(prompt, return_tensors='pt')

# Generate text autoregressively
output = model.generate(
    inputs['input_ids'],
    max_length=30,
    temperature=0.8,      # Statistics Course Part 10.1 — sampling temperature!
    do_sample=True,
    top_p=0.9              # Statistics Course Part 10.1 — nucleus sampling!
)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)
```

---

## 📊 BERT vs GPT — The Fundamental Split

| Aspect | BERT | GPT |
|--------|------|-----|
| Architecture | Encoder-only | Decoder-only |
| Context | BIDIRECTIONAL (sees full sentence) | UNIDIRECTIONAL (only past context) |
| Training objective | Masked Language Modeling (predict masked words) | Next-token prediction (predict next word) |
| Best for | UNDERSTANDING tasks (classification, search, embeddings) | GENERATION tasks (writing, chat, completion) |
| Can generate text? | No (not naturally — bidirectional breaks autoregression) | Yes — this is its core design purpose |

---

# 4.8 — Vision Transformer (ViT)

---

## 💡 Intuition — Treating Image Patches Like "Words"

```
RECALL Part 2 — CNNs use convolution's spatial inductive bias
(nearby pixels are related) to process images.

ViT (2020) asks: "What if we treat an image as a SEQUENCE of
patches, just like a sentence is a sequence of words, and apply
the SAME Transformer architecture used for language?"

PROCESS:
1. Split the image into FIXED-SIZE PATCHES (e.g., 16×16 pixels each)
2. FLATTEN each patch and project it into an embedding vector
   (treating each patch like a "word" or "token")
3. Add POSITIONAL ENCODING (Section 4.4) — since patches, like
   words, have no inherent order once flattened into a sequence
4. Feed this SEQUENCE OF PATCH EMBEDDINGS through a STANDARD
   Transformer Encoder (Section 4.5 — literally the SAME
   architecture as BERT!)
5. Use a special [CLS] token's final representation for
   classification (borrowed directly from BERT's approach!)
```

```
VISUAL:

Original Image (224×224):
┌─────────────────────┐
│ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ │   Split into 16×16 patches
│ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ │   → 14×14 = 196 patches total
│ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ │
│  ... (14×14 grid)   │
└─────────────────────┘
         │
         ↓ Flatten + Linear Projection (each patch → embedding vector)
         ↓ + Positional Encoding
         ↓
[Patch1] [Patch2] [Patch3] ... [Patch196]   ← Treated EXACTLY like
         ↓                                     a sequence of "words"!
[Standard Transformer Encoder — Section 4.5]
         ↓
   [CLS token output] → Classification head → "This is a tiger"
```

## 📊 ViT vs CNN — Trade-offs

```
✅ ViT ADVANTAGE: With ENOUGH training data (very large datasets),
   ViT can OUTPERFORM CNNs — attention can capture GLOBAL
   relationships between DISTANT image regions more directly
   than convolution's inherently LOCAL receptive fields

❌ ViT DISADVANTAGE: LACKS the spatial inductive bias that CNNs
   have built-in (nearby pixels matter more, translation
   invariance) — ViT must LEARN these useful patterns from data
   alone, requiring MUCH MORE training data to match CNN
   performance on smaller datasets

🎯 PRACTICAL 2026 GUIDANCE: For SMALLER datasets, CNNs (or
   CNN+Transformer hybrids) often still win. For MASSIVE datasets
   and when maximum accuracy matters more than data efficiency,
   ViT and its successors are increasingly dominant, especially
   as foundation/pre-trained ViT models (trained on huge datasets)
   become widely available for transfer learning (Part 2.5).
```

```python
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')

image = Image.open('tiger.jpg')
inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs)

predicted_class = outputs.logits.argmax(-1).item()
print(f"Predicted class: {model.config.id2label[predicted_class]}")
```

---

# 4.9 — Building a Transformer from Scratch

---

## 🐍 Complete Mini-Transformer Implementation

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                              -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads,
                                                  dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class MiniTransformer(nn.Module):
    """A complete, minimal Transformer encoder for classification."""
    def __init__(self, vocab_size, embed_dim=128, num_heads=4,
                 ff_dim=256, num_layers=3, num_classes=2, max_len=100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim, max_len)

        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.pos_encoding(x)

        for block in self.encoder_blocks:
            x = block(x)

        # Use MEAN POOLING across sequence for classification
        # (simpler alternative to BERT's [CLS] token approach)
        pooled = x.mean(dim=1)
        logits = self.classifier(pooled)
        return logits

# ── Test the complete model ──────────────────────────────────
model = MiniTransformer(vocab_size=10000, embed_dim=128, num_heads=4,
                          ff_dim=256, num_layers=3, num_classes=2)

sample_input = torch.randint(0, 10000, (4, 20))  # batch=4, seq_len=20
output = model(sample_input)
print(f"Output shape: {output.shape}")  # torch.Size([4, 2])

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")
```

```
🎯 CONGRATULATIONS: You've just built a COMPLETE, working
Transformer architecture from the ground up — the SAME
fundamental architecture (scaled up MASSIVELY, with additional
engineering refinements) that powers GPT-4, Claude, Gemini, and
every major LLM in 2026.

The GenAI Course builds directly on EVERYTHING in this chapter:
tokenization, embeddings, attention, and autoregressive generation
are the FOUNDATION for prompt engineering, RAG, fine-tuning, and
every other GenAI topic you'll study next.
```

---

# 📝 Practice Questions — Part 4

## 🟢 Beginner (10 Questions)

**Q1.** What problem does the Attention Mechanism solve, relative to the fixed-size bottleneck in Seq2Seq models?
**Q2.** In the Query-Key-Value analogy, what does each component represent?
**Q3.** Why is the attention formula's output passed through Softmax?
**Q4.** What is "Self"-Attention, specifically — self relative to what?
**Q5.** Why do we scale the dot product by √d_k in attention?
**Q6.** What problem does Positional Encoding solve?
**Q7.** What is the key difference between BERT and GPT in terms of architecture (encoder vs decoder)?
**Q8.** What is Masked Self-Attention, and why does GPT need it?
**Q9.** What does Multi-Head Attention allow the model to do that single-head attention cannot?
**Q10.** How does Vision Transformer (ViT) adapt the Transformer architecture (designed for text) to work with images?

## 🟡 Intermediate (10 Questions)

**Q11.** Explain why attention alone (without positional encoding) would treat "dog bites man" and "man bites dog" identically.
**Q12.** Walk through the complete self-attention computation (Q, K, V, scores, softmax, weighted sum) for a simple 2-word example of your choosing.
**Q13.** Why is BERT unsuitable for open-ended text generation, while GPT is well-suited for it?
**Q14.** Explain Cross-Attention in the Transformer decoder — how does it solve the Seq2Seq bottleneck problem from Part 3.6?
**Q15.** Why does Multi-Head Attention typically split the embedding dimension ACROSS heads (e.g., 512 total → 8 heads × 64 each) rather than using the full dimension in EACH head?
**Q16.** Explain the lower-triangular masking pattern used in GPT's masked self-attention, and why it's necessary for training.
**Q17.** Compare the parameter efficiency and inductive biases of CNNs versus Vision Transformers for image classification.
**Q18.** Why does a Transformer encoder block combine self-attention with a feed-forward network, rather than using ONLY attention layers?
**Q19.** Explain why residual/skip connections (borrowed from ResNet, Part 2.4) are essential in very deep Transformer architectures.
**Q20.** How does BERT's Masked Language Modeling training objective differ from GPT's next-token prediction objective, and why does this lead to different downstream capabilities?

## 🔴 Advanced (5 Questions)

**Q21.** Derive why, without the √d_k scaling factor, dot products QKᵀ tend to grow with embedding dimension, and explain the resulting effect on softmax gradients.
**Q22.** Explain the computational complexity of self-attention with respect to sequence length (hint: consider the QKᵀ computation), and why this becomes a practical bottleneck for VERY long sequences (relevant context for understanding LLM context window limitations in the GenAI course).
**Q23.** Compare how gradient flow works in a 24-layer Transformer (with residual connections) versus a 24-layer "plain" stack of attention+FFN blocks without residual connections, connecting to the vanishing gradient discussions from Parts 1 and 3.
**Q24.** Explain why Layer Normalization (not Batch Normalization) is used throughout Transformer architectures, connecting back to the reasoning in Part 1.9.
**Q25.** Design a complete architecture decision: would you use an Encoder-only (BERT-style), Decoder-only (GPT-style), or full Encoder-Decoder Transformer for: (a) a search engine's query understanding, (b) a code-completion tool, (c) a machine translation system. Justify each choice.

## 🚀 Data Science Scenarios (5 Questions)

**DS1.** An Indian legal-tech startup wants to build a system that can answer questions about legal documents by finding relevant passages. Would you use BERT-style or GPT-style architecture as your foundation? Explain your reasoning, previewing how this connects to RAG systems (GenAI Course Part 4).

**DS2.** A company wants to build an AI writing assistant that completes sentences as users type (like Gmail's Smart Compose). Which Transformer variant (encoder, decoder, or full seq2seq) is most appropriate, and why?

**DS3.** You're building a system to classify customer support tickets into categories (billing, technical, general). Would you use a pre-trained BERT model or a pre-trained GPT model as your starting point? Justify your choice considering the nature of the task.

**DS4.** Explain to a product manager why your team's chatbot (built on a GPT-style architecture) sometimes struggles with tasks requiring it to reference information from VERY early in a long conversation, connecting this to attention's computational complexity.

**DS5.** A medical imaging team is deciding between a CNN-based approach and a Vision Transformer approach for a tumor classification task with only 5,000 labeled training images. Walk through your recommendation, considering the data efficiency trade-offs discussed in Section 4.8.

---

# ✅ Key Solutions

**A1.** Instead of compressing the ENTIRE input into ONE fixed-size vector (Part 3.6's bottleneck), Attention allows the model to dynamically look back at ALL parts of the input and weight their relevance DIFFERENTLY for each part of the output being generated — preserving access to specific details regardless of input length.

**A5.** Without scaling, dot products QKᵀ grow larger in magnitude as embedding dimension d_k increases (since more terms are being summed). Large values pushed into softmax create extremely peaked distributions with very small gradients almost everywhere (similar to Sigmoid saturation), making training unstable. Dividing by √d_k keeps the scores in a well-behaved range regardless of dimension size.

**A8.** Masked Self-Attention restricts each position to only attend to PREVIOUS positions (not future ones), enforced via a lower-triangular mask. GPT needs this because it's trained for AUTOREGRESSIVE generation (predicting the next word given only previous words) — without masking, the model could "cheat" during training by looking at the answer (future words) it's supposed to be predicting, making the training objective meaningless for actual generation.

**A13.** BERT uses FULL bidirectional self-attention (every word attends to every other word, including future ones) — this is fundamentally INCOMPATIBLE with autoregressive generation, since generation requires predicting each word using ONLY previous context (you can't use "future" words that haven't been generated yet!). GPT uses masked self-attention specifically designed to only see past context, exactly matching what's available during actual step-by-step generation.

**A17.** CNNs have a built-in INDUCTIVE BIAS: nearby pixels are more likely related (locality) and patterns should be recognized regardless of position (translation invariance via parameter sharing, Part 2.1) — this bias helps CNNs learn effectively from SMALLER datasets. ViT lacks this built-in bias (attention treats all patches as potentially equally related regardless of spatial distance) — it must LEARN useful spatial relationships purely from data, requiring MUCH LARGER training datasets to match or exceed CNN performance, but potentially capturing more flexible, GLOBAL relationships when sufficient data is available.

**DS1.** BERT-style (encoder-only) architecture — this is fundamentally an UNDERSTANDING/RETRIEVAL task (finding relevant passages that answer a question), not a GENERATION task. BERT's bidirectional embeddings excel at creating rich semantic representations for SEMANTIC SIMILARITY matching (comparing a question's embedding against document passage embeddings to find the most relevant ones) — this is EXACTLY the embedding-based retrieval approach that underlies RAG (Retrieval-Augmented Generation) systems, which you'll study in depth in the GenAI Course Part 4. (Often, production RAG systems THEN use a GPT-style model to generate a natural language ANSWER using the retrieved passages — combining BOTH architectures' strengths.)

**DS4.** GPT-style architectures process attention with computational complexity that scales QUADRATICALLY with sequence length (since the QKᵀ computation compares EVERY pair of positions). For very long conversations, this creates both computational cost AND practical CONTEXT WINDOW limits — information from very early in a long conversation may fall OUTSIDE the model's effective context window, or (even within the window) the attention mechanism may allocate relatively LESS weight to very distant tokens compared to recent ones in practice, especially if the model wasn't specifically trained to handle very long-range dependencies well. This is an active area of research (long-context Transformers, alternative architectures) covered further in the GenAI Course.

---

# 💼 Interview Questions — Part 4

**IQ1.** "Explain the intuition behind Query, Key, and Value in the attention mechanism."
**A:** "Think of it like a library search: the Query represents 'what am I looking for right now' — for a given word, what kind of context is relevant to understanding it. The Key represents 'what does each position in the sequence offer' — a searchable summary of each word's content. We compute how well the Query matches each Key (via dot product) to get relevance scores, then convert these to a probability distribution via softmax. Finally, the Value represents the ACTUAL content we retrieve — we take a weighted combination of all Values, weighted by how relevant each position's Key was to our Query. This gives each word an updated representation informed by the most relevant other words in the sequence."

**IQ2.** "Why does the Transformer need positional encoding, given that RNNs don't need anything similar?"
**A:** "RNNs process sequences step-by-step, so the ORDER is inherently built into the computation — word 2 is processed after word 1, naturally encoding sequential position. Self-attention, however, computes relationships between ALL pairs of positions SIMULTANEOUSLY and PURELY based on content similarity — if you shuffled the input words, attention would compute the identical relevance scores for the same word pairs, completely losing ordering information. Positional encoding explicitly injects position information into each word's embedding before attention is applied, giving the model the information it needs to understand sequential relationships that attention alone cannot capture."

**IQ3.** "Compare BERT and GPT — when would you use each?"
**A:** "BERT is an encoder-only architecture using full bidirectional attention, trained via masked language modeling — it excels at UNDERSTANDING tasks: classification, named entity recognition, semantic search, and generating rich contextual embeddings for retrieval systems. GPT is a decoder-only architecture using masked (causal) self-attention, trained via next-token prediction — it excels at GENERATION tasks: open-ended writing, chatbots, code completion, translation. The key architectural difference — bidirectional vs unidirectional attention — directly determines their capabilities: BERT's bidirectional context makes it powerful for understanding but incompatible with autoregressive generation, while GPT's causal masking is specifically designed to match the constraints of step-by-step generation."

**IQ4.** "Walk me through how you'd build a Transformer encoder block from the components covered in this course."
**A:** "A Transformer encoder block combines several concepts from earlier in the course: first, Multi-Head Self-Attention lets each position gather relevant context from all other positions using multiple parallel 'perspectives.' This is wrapped in a residual connection — borrowed directly from ResNet's skip connections — adding the block's input to its output, which helps gradient flow through many stacked layers. This sum is passed through Layer Normalization (not Batch Norm, since it needs to work independently of batch composition and sequence length). Then a position-wise Feed-Forward Network — essentially a small MLP with GELU activation — processes each position independently, again wrapped in another residual connection and LayerNorm. Stack several of these blocks together, add positional encoding at the input, and you have a complete Transformer encoder — essentially the BERT architecture."

---

# 📌 Part 4 Summary

## 📐 Formula Sheet

| Concept | Formula |
|---------|---------|
| Scaled Dot-Product Attention | softmax(QKᵀ/√d_k)V |
| Multi-Head Attention | Concat(head₁,...,headₕ)Wᴼ |
| Positional Encoding (sin) | PE(pos,2i) = sin(pos/10000^(2i/d_model)) |
| Positional Encoding (cos) | PE(pos,2i+1) = cos(pos/10000^(2i/d_model)) |
| Encoder block | LayerNorm(x + Attention(x)), then LayerNorm(x + FFN(x)) |

## ⚡ Quick Reference

```
Understanding/classification/embeddings task?  → BERT (Encoder-only)
Generation/completion/chat task?                → GPT (Decoder-only)
Translation (input → different output)?          → Full Encoder-Decoder
Image classification, large dataset?             → ViT competitive with CNN
Image classification, smaller dataset?            → CNN often still wins
```

## ⚠️ Common Mistakes

| Mistake | Fix |
|---------|-----|
| Forgetting positional encoding | Attention has NO inherent order — must add explicitly |
| Skipping the √d_k scaling factor | Causes softmax saturation, unstable training |
| Using BERT for text generation | BERT is bidirectional — use GPT-style for generation |
| No masking in decoder self-attention | Model would "cheat" by seeing future tokens |
| Removing residual connections in deep Transformers | Gradient flow breaks down without them |

---

*Part 4 Complete | Next: Part 5 — Generative Models*
