# 🧠 Deep Learning — Complete Study Material (2026 Edition)
# PART 8 — DL for NLP

> **Chapter Goal:** Apply everything from Parts 3, 4, and 7 — RNNs, Transformers, BERT, GPT, and Hugging Face — to solve the six most common real-world NLP tasks with complete, working code.

---

# 🗺️ Chapter Roadmap

```
8.1  Text Classification
8.2  Named Entity Recognition (NER)
8.3  Sentiment Analysis
8.4  Text Summarization
8.5  Machine Translation
8.6  Question Answering
```

---

# 8.1 — Text Classification

---

## 💡 Intuition — Assigning a Category to Text

```
Text Classification assigns a document to ONE (or more) predefined
categories — spam/not spam, news topic, support ticket type.

RECALL Part 4.6: BERT's [CLS] token representation summarizes
the WHOLE sequence — this makes BERT-family models NATURALLY
suited for classification tasks.
```

---

## 🐍 Complete Fine-Tuning Pipeline

```python
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                           TrainingArguments, Trainer)
from datasets import load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# ── Load data (e.g., classifying Indian news articles by category) ──
dataset = load_dataset('ag_news')  # example: news topic classification

tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
model = AutoModelForSequenceClassification.from_pretrained(
    'distilbert-base-uncased', num_labels=4  # 4 news categories
)

def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length',
                      truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# ── Evaluation metrics (ML Course Part 3.9 concepts, applied to NLP!) ──
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, predictions),
        'f1': f1_score(labels, predictions, average='weighted')
    }

# ── The Trainer API handles the ENTIRE training loop ─────────────
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,           # small LR — Part 2.5, fine-tuning!
    weight_decay=0.01,             # Part 1.10 — regularization
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    compute_metrics=compute_metrics
)

trainer.train()

# ── Inference on new text ───────────────────────────────────────
import torch
text = "The Sensex hit a new record high today amid strong FII inflows."
inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
with torch.no_grad():
    logits = model(**inputs).logits
predicted_class = torch.argmax(logits, dim=-1).item()
print(f"Predicted category: {predicted_class}")
```

---

# 8.2 — Named Entity Recognition (NER)

---

## 💡 Intuition — Finding "Who, What, Where" in Text

```
NER identifies and CATEGORIZES specific entities mentioned in text:

"Narendra Modi visited Infosys headquarters in Bengaluru on Monday."
    [PERSON]              [ORG]              [LOCATION]  [DATE]

Unlike whole-document classification, NER is a TOKEN-LEVEL task
— EVERY individual word/token gets its OWN label!
```

---

## 📖 The BIO Tagging Scheme

```
B-TYPE: Beginning of an entity of type TYPE
I-TYPE: Inside/continuation of an entity (for multi-word entities)
O:      Outside — not part of any entity

Example: "Narendra Modi visited Infosys headquarters"

Token:    Narendra  Modi     visited  Infosys   headquarters
Label:    B-PER      I-PER     O        B-ORG     O

"Narendra Modi" is ONE entity spanning TWO tokens — BIO tagging
correctly represents this using B- for the FIRST token, I- for
CONTINUATION tokens of the SAME entity.
```

## 🐍 Python: NER with Hugging Face

```python
from transformers import pipeline

ner_pipeline = pipeline('ner', model='dslim/bert-base-NER',
                          aggregation_strategy='simple')

text = "Narendra Modi visited Infosys headquarters in Bengaluru on Monday."
entities = ner_pipeline(text)

for entity in entities:
    print(f"{entity['word']}: {entity['entity_group']} "
          f"(confidence: {entity['score']:.3f})")

# ── Fine-tuning a custom NER model (token classification) ──────────
from transformers import AutoModelForTokenClassification

label_list = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']
model = AutoModelForTokenClassification.from_pretrained(
    'bert-base-cased', num_labels=len(label_list)
)

# NOTE: NER requires careful tokenization alignment — since subword
# tokenization (Part 7.3) can split ONE word into MULTIPLE tokens,
# labels must be correctly aligned to the resulting subword pieces!

def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(examples['tokens'], truncation=True,
                                    is_split_into_words=True)
    labels = []
    for i, label in enumerate(examples['ner_tags']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)   # special tokens ignored in loss
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)   # only label the FIRST subword
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs['labels'] = labels
    return tokenized_inputs
```

---

# 8.3 — Sentiment Analysis

---

## 💡 Recap and Nuances

```
You've seen basic sentiment analysis via the pipeline API
(Part 7.1). Real-world sentiment analysis has important nuances:

DOCUMENT-LEVEL: Overall sentiment of an entire review
ASPECT-BASED (ABSA): Different sentiment for DIFFERENT aspects
                       within the SAME text!

Example review: "The Swiggy delivery was fast, but the food
                  was cold and the packaging was terrible."

Document-level: Mixed/Negative (overall)

Aspect-based:
  delivery_speed: POSITIVE
  food_quality:   NEGATIVE  
  packaging:      NEGATIVE

ABSA requires identifying BOTH the aspect terms AND their
associated sentiment — combining NER-style extraction (Section
8.2) with classification (Section 8.1)!
```

```python
from transformers import pipeline

# ── Standard document-level sentiment ──────────────────────────
sentiment_pipeline = pipeline('sentiment-analysis',
    model='cardiffnlp/twitter-roberta-base-sentiment-latest')

reviews = [
    "The Swiggy delivery was fast, but the food was cold.",
    "Amazing service from the Ola driver, very courteous!",
    "The product broke within a week, totally disappointed."
]

for review in reviews:
    result = sentiment_pipeline(review)
    print(f"{review[:50]}... → {result[0]['label']} ({result[0]['score']:.3f})")

# ── Multi-class sentiment (beyond just positive/negative) ─────────
finegrained_pipeline = pipeline('sentiment-analysis',
    model='nlptown/bert-base-multilingual-uncased-sentiment')
# Returns 1-5 star rating predictions, not just binary sentiment
```

---

# 8.4 — Text Summarization

---

## 💡 Two Fundamentally Different Approaches

```
EXTRACTIVE Summarization: SELECT and COMBINE existing sentences
                            DIRECTLY from the source text (no new
                            words generated)

ABSTRACTIVE Summarization: GENERATE genuinely NEW sentences that
                             capture the meaning, potentially using
                             words/phrasings NOT in the original
                             (like a human writing a summary)

Extractive is SAFER (guaranteed factually grounded in source
text, since it only COPIES) but can feel disjointed.
Abstractive produces MORE NATURAL summaries but risks
"HALLUCINATION" (generating plausible-sounding but factually
INCORRECT content) — a critical concern covered extensively in
the GenAI Course's discussion of LLM reliability!
```

## 🐍 Python: Abstractive Summarization (Encoder-Decoder, Part 3.6/4.5)

```python
from transformers import pipeline

summarizer = pipeline('summarization', model='facebook/bart-large-cnn')
# BART is an Encoder-Decoder Transformer (Part 4.5) — combines
# BERT-style bidirectional ENCODING with GPT-style autoregressive
# DECODING (Section 4.7) — ideal architecture for summarization!

article = """
India's space agency ISRO successfully launched Chandrayaan-3 in
2023, making India the fourth country to achieve a soft landing
on the Moon and the first to land near the lunar south pole. The
mission carried a lander named Vikram and a rover named Pragyan.
This achievement marked a significant milestone in India's space
exploration program, following the partial success of Chandrayaan-2
in 2019. The successful landing has opened new possibilities for
studying the Moon's south polar region, believed to contain water ice.
"""

summary = summarizer(article, max_length=60, min_length=20, do_sample=False)
print(summary[0]['summary_text'])
```

## 🐍 Python: Extractive Summarization (Simplified Approach)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def extractive_summarize(text, num_sentences=3):
    """Select the most 'central' sentences using TF-IDF similarity
       (ML Course Part 7.3 concepts, applied to summarization)."""
    sentences = text.split('. ')

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(sentences)

    # Compute similarity of each sentence to ALL others
    similarity_matrix = cosine_similarity(tfidf_matrix)
    sentence_scores = similarity_matrix.sum(axis=1)

    # Select the TOP-scoring sentences (most "central"/representative)
    top_indices = np.argsort(sentence_scores)[-num_sentences:]
    top_indices = sorted(top_indices)  # preserve original order

    summary = '. '.join([sentences[i] for i in top_indices])
    return summary
```

---

# 8.5 — Machine Translation

---

## 💡 Connecting Back to Part 3.6 and Part 4.5

```
Machine Translation is THE classic Seq2Seq problem (Part 3.6)
— input and output sequences of POSSIBLY different lengths, in
DIFFERENT languages.

Modern translation systems use the FULL Encoder-Decoder
Transformer architecture (Part 4.5): the ENCODER processes the
SOURCE language sentence with full bidirectional attention, the
DECODER GENERATES the TARGET language translation autoregressively,
using CROSS-ATTENTION to reference the encoder's understanding
of the source sentence at EVERY generation step.
```

```python
from transformers import MarianMTModel, MarianTokenizer

# ── Pre-trained translation model (Helsinki-NLP's OPUS models) ────
model_name = 'Helsinki-NLP/opus-mt-en-hi'  # English → Hindi
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

text = "Deep learning is transforming how we build AI systems."
inputs = tokenizer(text, return_tensors='pt', padding=True)

translated = model.generate(**inputs)
translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)
print(f"English: {text}")
print(f"Hindi: {translated_text}")

# ── Using the pipeline API (simpler) ────────────────────────────
translator = pipeline('translation_en_to_hi',
                        model='Helsinki-NLP/opus-mt-en-hi')
result = translator("India has a rich history of scientific innovation.")
print(result[0]['translation_text'])
```

---

## 📊 Evaluating Translation Quality — BLEU Score

```
BLEU (Bilingual Evaluation Understudy) measures OVERLAP between
the MODEL's translation and one or more HUMAN REFERENCE translations,
based on matching n-grams (sequences of n consecutive words).

Higher BLEU = more overlap with human references = generally
better translation (though BLEU has known limitations — doesn't
capture semantic correctness perfectly, penalizes valid
paraphrases that differ from the specific reference wording).
```

```python
from sacrebleu import corpus_bleu

references = [["भारत में वैज्ञानिक नवाचार का समृद्ध इतिहास है।"]]
hypothesis = ["भारत में वैज्ञानिक नवाचार का एक समृद्ध इतिहास है।"]

bleu = corpus_bleu(hypothesis, references)
print(f"BLEU score: {bleu.score:.2f}")
```

---

# 8.6 — Question Answering

---

## 💡 Two Types — Extractive vs Generative

```
EXTRACTIVE QA: Find the EXACT SPAN of text within a given
                CONTEXT passage that answers the question
                (BERT-style, Part 4.6 — this is one of BERT's
                signature applications!)

GENERATIVE QA: GENERATE a NEW answer in natural language,
                 potentially SYNTHESIZING information, not
                 limited to exact spans from a source text
                 (GPT-style, Part 4.7)

🎯 THIS DISTINCTION IS FOUNDATIONAL FOR THE GENAI COURSE:
RAG (Retrieval-Augmented Generation, GenAI Course Part 4) 
typically COMBINES both — EXTRACTIVE-style retrieval to find
relevant passages, THEN GENERATIVE synthesis to compose a
natural language answer using those retrieved passages!
```

## 🐍 Python: Extractive Question Answering

```python
from transformers import pipeline

qa_pipeline = pipeline('question-answering',
                          model='deepset/roberta-base-squad2')

context = """
The Reserve Bank of India (RBI) is India's central banking
institution, established in 1935. It is responsible for the
regulation of the Indian banking system and formulation of
monetary policy. The RBI's headquarters is located in Mumbai.
"""

questions = [
    "When was RBI established?",
    "Where is RBI headquartered?",
    "What is RBI responsible for?"
]

for question in questions:
    result = qa_pipeline(question=question, context=context)
    print(f"Q: {question}")
    print(f"A: {result['answer']} (confidence: {result['score']:.3f})\n")
```

## 🐍 Python: Generative Question Answering

```python
from transformers import pipeline

generator = pipeline('text-generation', model='gpt2')

context = """
The Reserve Bank of India (RBI) is India's central banking
institution, established in 1935.
"""

prompt = f"Context: {context}\nQuestion: What does RBI do?\nAnswer:"
response = generator(prompt, max_length=100, num_return_sequences=1)
print(response[0]['generated_text'])

# 📌 NOTE: This simple GPT-2 example is illustrative — production
# GENERATIVE QA systems in 2026 use much more capable models
# (GPT-4-class, Claude, Gemini) with RAG architectures for
# grounding answers in retrieved, verified source material,
# extensively covered in the GenAI Course.
```

---

# 📝 Practice Questions — Part 8

## 🟢 Beginner (10 Questions)

**Q1.** What is Text Classification, and which Transformer component (BERT/GPT) is naturally suited for it?
**Q2.** What does the "B" and "I" mean in BIO tagging for NER?
**Q3.** What is the difference between document-level and aspect-based sentiment analysis?
**Q4.** What is the key difference between Extractive and Abstractive summarization?
**Q5.** Why might Abstractive summarization risk "hallucination" while Extractive summarization does not?
**Q6.** What architecture (encoder-only, decoder-only, or encoder-decoder) is best suited for Machine Translation, and why?
**Q7.** What does BLEU score measure?
**Q8.** What is the difference between Extractive and Generative Question Answering?
**Q9.** Why does NER require special handling when using subword tokenization?
**Q10.** What does RAG combine, in terms of Extractive and Generative approaches?

## 🟡 Intermediate (10 Questions)

**Q11.** Explain why BERT's [CLS] token is well-suited for Text Classification but BERT itself is unsuitable for open-ended text generation.
**Q12.** Walk through why NER labels use -100 for non-first subword tokens during training (referencing the tokenize_and_align_labels code).
**Q13.** Why is BART (Encoder-Decoder) a natural architecture choice for Summarization, combining ideas from both Part 4.6 and 4.7?
**Q14.** Explain a limitation of BLEU score as a translation quality metric, and why human evaluation often remains necessary.
**Q15.** Compare Extractive QA (finding a span) and Generative QA (generating text) in terms of factual reliability trade-offs.
**Q16.** Why might Aspect-Based Sentiment Analysis require combining NER-style extraction with classification?
**Q17.** Explain why fine-tuning uses a much SMALLER learning rate (Part 2.5 concept) than training from scratch, in the context of the text classification pipeline shown.
**Q18.** Why does the Hugging Face Trainer API represent a significant productivity improvement over writing custom training loops (Part 1.6) for standard NLP tasks?
**Q19.** Explain how Cross-Attention (Part 4.5) enables the Decoder in a Machine Translation model to reference the Encoder's understanding of the source sentence.
**Q20.** Why would a legal or medical QA application likely prefer Extractive QA over pure Generative QA, despite Generative QA's more natural-sounding outputs?

## 🔴 Advanced (5 Questions)

**Q21.** Design a complete Aspect-Based Sentiment Analysis pipeline combining NER-style aspect extraction (Section 8.2) with sentiment classification (Section 8.3) for restaurant reviews.
**Q22.** Explain why Extractive Summarization using TF-IDF-based sentence centrality (as shown in the code example) is fundamentally a different paradigm from Neural Abstractive Summarization — connecting to ML Course concepts versus DL Course concepts.
**Q23.** Compare the computational and reliability trade-offs of using a small, fine-tuned BERT model for Extractive QA versus a large, general-purpose LLM for Generative QA in a customer-facing application.
**Q24.** Explain how you would evaluate a Named Entity Recognition system's performance, considering the token-level nature of predictions (referencing ML Course Part 3.9's classification metrics, adapted for this context).
**Q25.** Design a complete multilingual NLP pipeline for an Indian company needing to handle customer support in Hindi, English, and Tamil — considering tokenization, model choice, and fine-tuning strategy from this chapter and Part 7.

## 🚀 Data Science Scenarios (5 Questions)

**DS1.** An Indian e-commerce company wants to automatically categorize customer support tickets (billing, shipping, product quality, returns) AND extract key entities (order numbers, product names) from each ticket. Design your complete NLP pipeline combining techniques from this chapter.

**DS2.** A news aggregator wants to provide both a quick 1-sentence summary AND identify all people/organizations mentioned in each article. Walk through your complete technical approach.

**DS3.** A company building a multilingual chatbot for Indian languages needs translation, sentiment understanding, and question-answering capabilities. Design your architecture, considering which pre-trained models and fine-tuning approaches (referencing Part 7's LoRA) you'd use.

**DS4.** Your Extractive QA system frequently returns technically correct but unhelpfully SHORT answers (e.g., just "1935" instead of a fuller explanation) for customer-facing use. Would you switch to Generative QA, and what trade-offs would you communicate to stakeholders?

**DS5.** A pharmaceutical company needs to extract specific drug names, dosages, and side effects from clinical documents with HIGH accuracy requirements (errors could have serious consequences). Design your NER approach, including how you'd validate reliability before deployment.

---

# ✅ Key Solutions

**A1.** Text Classification assigns a document to a predefined category. BERT (encoder-only, Part 4.6) is naturally suited because its [CLS] token learns a representation summarizing the ENTIRE input sequence through full bidirectional self-attention, making it ideal for whole-document classification tasks.

**A5.** Extractive summarization only COPIES/SELECTS existing sentences directly from the source, so anything in the summary is GUARANTEED to be factually present in the original text. Abstractive summarization GENERATES new phrasing/sentences, which introduces the risk that the model might generate plausible-sounding but factually INCORRECT statements not actually supported by the source — this "hallucination" risk is a fundamental concern with any generative (rather than purely extractive/retrieval-based) approach.

**A9.** Subword tokenization (Part 7.3) can split ONE original word into MULTIPLE tokens (e.g., "Bengaluru" might become ["Ben", "##gal", "##uru"]). Since NER labels are typically assigned at the WORD level in training data, but the model operates on SUBWORD tokens, we must carefully ALIGN word-level labels to the resulting subword tokens — typically applying the label only to the FIRST subword of each word, and using a special ignore-value (-100) for subsequent subwords of that same word, so they don't contribute to the training loss.

**A14.** BLEU score measures n-gram OVERLAP with reference translations — it can penalize a translation that's SEMANTICALLY correct but uses DIFFERENT valid wording/phrasing than the specific reference translation used for comparison (there are often MULTIPLE equally valid ways to translate a sentence). This means a linguistically excellent translation might receive a LOWER BLEU score simply for not matching the reference's exact word choices, which is why human evaluation remains an important complement to automated metrics like BLEU.

**A20.** Legal and medical domains have HIGH-STAKES accuracy requirements where FACTUAL GROUNDING is critical — an incorrect answer could have serious real-world consequences. Extractive QA GUARANTEES the answer comes DIRECTLY from a verified source document (the exact text span), providing an inherent factual grounding and auditability that pure Generative QA cannot guarantee, since generative models can hallucinate plausible-sounding but incorrect information, which is particularly dangerous in these high-stakes domains.

**DS1.** (1) Ticket categorization: Fine-tune a BERT-based text classification model (Section 8.1) on historical labeled tickets, using categories like billing/shipping/product quality/returns. (2) Entity extraction: Use a fine-tuned NER model (Section 8.2) to extract order numbers (likely a custom entity type requiring fine-tuning on company-specific data) and product names. (3) Combined pipeline: For each incoming ticket, run BOTH models — the classification model routes the ticket to the correct support team, while extracted entities (order number, product) are automatically populated into the support system, reducing manual data entry and speeding resolution. (4) Consider using Hugging Face's Trainer API (as shown in Section 8.1) for efficient fine-tuning, potentially with LoRA (Part 7.5) if using a larger base model for better efficiency.

**DS4.** I'd carefully consider a HYBRID approach rather than a full switch: use Extractive QA to RELIABLY identify the core factual answer (ensuring accuracy), then use a Generative model to EXPAND/CONTEXTUALIZE that extracted fact into a more natural, complete response — this is conceptually similar to how RAG systems work (GenAI Course preview). I'd communicate to stakeholders: pure Generative QA offers more natural, complete-feeling answers but introduces hallucination risk (the model might generate additional "helpful-sounding" but factually unverified details beyond what's actually in the source); a hybrid approach can capture much of the naturalness benefit while maintaining stronger factual grounding by keeping the core answer extraction-based and only using generation for natural language framing around that verified fact.

---

# 💼 Interview Questions — Part 8

**IQ1.** "How would you approach building a Named Entity Recognition system for a new domain (e.g., extracting medical terms from clinical notes)?"
**A:** "I'd start by fine-tuning a pre-trained model (likely a BERT-variant, given NER's need for bidirectional context understanding) rather than training from scratch, leveraging transfer learning (Part 2.5/7). I'd need domain-specific labeled data using the BIO tagging scheme, being careful to properly align labels with subword tokenization (a common source of bugs). For a specialized domain like medical text, I'd particularly evaluate whether a domain-specific pre-trained model (like BioBERT or ClinicalBERT, pre-trained on medical text) provides better starting representations than general-purpose BERT. Given the potentially small amount of labeled domain data typically available, I'd also consider Parameter-Efficient Fine-Tuning approaches (LoRA, Part 7.5) to get strong performance without needing massive labeled datasets, and I'd rigorously evaluate using precision/recall/F1 at the entity level (not just token level), given the high-stakes nature of medical information extraction."

**IQ2.** "Explain the trade-offs between Extractive and Generative approaches for a Question Answering system."
**A:** "Extractive QA identifies an exact answer SPAN within a provided context — it's highly RELIABLE and factually GROUNDED (the answer literally comes from the source), auditable, and computationally efficient, but LIMITED to information explicitly present in the context, and answers can feel unnaturally terse or require the exact phrasing to exist in the source. Generative QA can synthesize more natural, comprehensive answers, potentially COMBINING information from multiple parts of a context or even external knowledge, but introduces hallucination risk — the model might generate plausible-sounding but factually incorrect content. For high-stakes applications (legal, medical, financial), I'd lean toward extractive or a carefully-grounded hybrid approach; for more conversational, lower-stakes applications where natural-sounding responses matter more, generative approaches (especially modern RAG-based systems that combine retrieval grounding with generative fluency) are often preferred."

**IQ3.** "Why is the Encoder-Decoder Transformer architecture particularly well-suited for Machine Translation and Summarization, but not typically used for simple text classification?"
**A:** "Both Machine Translation and Summarization are fundamentally SEQUENCE-TO-SEQUENCE tasks — the OUTPUT is itself a variable-length sequence that needs to be GENERATED, not just a single classification label. The Encoder processes the full INPUT with bidirectional attention, building rich contextual understanding, while the Decoder GENERATES the output sequence autoregressively, using Cross-Attention to reference relevant parts of the encoder's understanding at each generation step — this architecture directly matches the task structure. Text Classification, by contrast, only needs a SINGLE output label — an Encoder-only architecture (like BERT) is more efficient and naturally sufficient, since there's no need for the sequential GENERATION capability that the Decoder provides; using a full Encoder-Decoder for simple classification would be architecturally unnecessary overhead."

---

# 📌 Part 8 Summary

## ⚡ Quick Reference — Task to Architecture Mapping

```
Text Classification      → Encoder-only (BERT-style), [CLS] token
NER (Token Classification) → Encoder-only (BERT-style), per-token output
Sentiment Analysis         → Encoder-only (BERT-style) classification
Extractive Summarization   → Statistical/embedding similarity (no fine-tuning needed)
Abstractive Summarization  → Encoder-Decoder (BART/T5-style)
Machine Translation        → Encoder-Decoder (full Seq2Seq Transformer)
Extractive QA              → Encoder-only (BERT-style), span prediction
Generative QA               → Decoder-only (GPT-style) or Encoder-Decoder
```

## ⚠️ Common Mistakes

| Mistake | Fix |
|---------|-----|
| Using GPT-style models for classification | BERT-style typically more efficient/appropriate |
| Misaligning NER labels with subword tokens | Use -100 ignore-label for non-first subwords |
| Trusting BLEU score alone for translation quality | Complement with human evaluation |
| Using Generative QA for high-stakes factual answers | Consider Extractive or hybrid grounded approaches |
| Using full fine-tuning by default | Consider LoRA (Part 7.5) for efficiency |

---

*Part 8 Complete | Next: Part 9 — DL Deployment*
