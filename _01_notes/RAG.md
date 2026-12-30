### [[dl_moc]]  
# **Retrieval-Augmented Generation (RAG)**

**Tags**:: #llm
**Links**:: [[LLMs]] · [[Contrastive Learning]] · [[Word Embeddings]] · [[CLIP]] · [[Attention]] · [[BPE]] · [[CoT Prompting]] · [[GRPO]]


**Retrieval-Augmented Generation (RAG)** means: before a language model answers, look up relevant text and put it in front of the model. The model then has two kinds of memory. <span style="color:rgb(255, 255, 0)"><b>Parametric memory</b></span> is what training stored in the weights. <span style="color:rgb(255, 255, 0)"><b>Non-parametric memory</b></span> is a searchable collection of documents outside the model, which you can read, edit and cite. The name comes from [Lewis et al., 2020](https://arxiv.org/abs/2005.11401), who trained the search part and the writing part together. REALM ([Guu et al., 2020](https://arxiv.org/abs/2002.08909)) had just done something similar for pre-training. Today "RAG" usually means the simpler version: search, paste the results into the prompt, and let an already-trained LLM answer.

The note follows two courses. Jurafsky & Martin's Stanford textbook *Speech and Language Processing*, [Ch. 11 "Information Retrieval and Retrieval-Augmented Generation"](https://web.stanford.edu/~jurafsky/slp3/11.pdf) (draft of Aug 2026), gives the order: word search → vector search → generation. The CMU **11-711** lecture [*Retrieval and RAG*](https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-10-rag.pdf) (Asai, Spring 2026) gives the datastore / retriever / LM split. Formulas and numbers are checked against the original papers.

**Notation.** Symbols follow SLP ($q$ for the question, $d$ for a passage). The last column translates the papers and flags clashes with other notes.

| Symbol | Meaning | Source equivalents · clashes |
|---|---|---|
| $q$ | the question (query) | Lewis: $x$. [[GRPO]] also uses $q$ for the prompt |
| $d$; $\mathcal D$; $N$ | one passage (chunk); the whole collection; number of passages in it | Lewis: $z$; DPR: $p$. Not a dimension, and not the data point $z$ of [[Flow Matching]] |
| $y = (y_1, \dots, y_T)$ | the answer, token by token | same in Lewis |
| $k$ | how many passages are retrieved | Lewis: top-$K$. Not BM25's $k_1$ |
| $t$; $c(t,d)$ | a word; how many times it appears in $d$ | SLP: $\text{count}(t,d)$. Not time |
| $\text{df}_t$ | number of passages that contain the word $t$ | same in SLP |
| $\mathbf q, \mathbf d$ | vectors (embeddings) of $q$ and $d$ | SLP: $\mathbf z_q, \mathbf z_d$; Lewis: $q(x), d(z)$ |
| $s(q,d)$ | relevance score: higher means a better match | DPR: $\text{sim}(q,p)$ |
| $p_\eta(d \mid q)$ | retriever, with parameters $\eta$ | Lewis: $p_\eta(z \mid x)$ |
| $p_\theta(y_i \mid q, d, y_{1:i-1})$ | generator (the language model), with parameters $\theta$ | Lewis: $p_\theta(y_i \mid x, z, y_{1:i-1})$ |

## Motivation
---
A language model that answers only from its weights has four problems:

- **Hallucination**: it can state false things with full confidence. SLP cites a study in which LLMs hallucinated on 69–88% of questions about legal cases.
- **Knowledge staleness**: it knows nothing that happened after its training data was collected.
- **Attribution**: it cannot reliably point to where a fact came from.
- **Long-tail and private knowledge**: rare facts are thin in the training data, and your company documents are not there at all.

RAG helps with all four, because the answer can be based on text that is in front of the model. It reduces these problems but does not remove them (see [[#Limitations]]).

**Updating knowledge means swapping the index.** Lewis et al. tested this with 82 world leaders who changed between 2016 and 2018, asking questions like "Who is the President of Peru?":

| Correct answers | 2016 leaders | 2018 leaders |
|---|---|---|
| Wikipedia index from 2016 | **70%** | 4% |
| Wikipedia index from 2018 | 12% | **68%** |

The model weights were the same in every cell. Only the documents changed.

**RAG or fine-tuning?** Fine-tuning stores facts in the weights, where they are hard to update and hard to trace. RAG stores them as text. [Ovadia et al., 2023](https://arxiv.org/abs/2312.05934) compared RAG with unsupervised fine-tuning (continuing training on the raw documents) and found RAG consistently better, both for facts seen in pre-training and for new ones. <span style="color:rgb(0, 176, 240)">Rule of thumb: use RAG to add facts, fine-tuning to change behavior (format, tone, skills).</span>

**When you don't need RAG.** If all your documents fit in the context window, you can paste them all in. [Anthropic, 2024](https://www.anthropic.com/engineering/contextual-retrieval) suggests this below about 200,000 tokens (roughly 500 pages).

## The Pipeline
---
![[rag_pipeline.png|700]]
*Blue: prepared once. Red: runs for every question. The index is where the two meet.*

**Stage 1: indexing (offline).**
1. **Chunk**: cut the documents into passages, typically 100–500 tokens.
2. **Embed**: turn each passage into a vector, $\mathbf d_i = \text{Enc}(d_i)$.
3. **Index**: store the vectors in a structure built for fast search (FAISS, Pinecone, Weaviate). For word search, also store which words appear in which passage.

**Stage 2: retrieval (online).** Embed the question, score the passages, and keep the best $k$:
$$
R(q) = \underset{d \in \mathcal D}{\text{top-}k}\; s(q, d)
$$
Optionally, a slower and more accurate model re-orders the results (see [[#Reranking]]).

**Stage 3: generation (online).** Put the passages and the question in one prompt:
```
[1] {retrieved chunk 1}
[2] {retrieved chunk 2}
...
Answer the question using only the texts above. Cite them as [n].
If they do not contain the answer, say so.
Question: {user query}
```
The LLM then writes the answer one token at a time, conditioned on all of it (SLP §11.4):
$$
p(y \mid q) = \prod_{i=1}^{T} p_\theta\big(y_i \mid R(q),\, q,\, y_{1:i-1}\big)
$$

The numbered passages are what make citations possible. [Gao et al., 2023](https://arxiv.org/abs/2305.14627) study this kind of prompt.

## Chunking
---
**Chunking** decides what one search result is. If chunks are too big, one vector has to stand for many topics and the prompt fills with irrelevant text. If they are too small, a chunk loses the context that makes it understandable.

| Strategy | Description | Notes |
|----------|-------------|----------|
| **Fixed-size** | Split every $n$ tokens, with or without overlap | Simple, fast baseline |
| **Sentence-based** | Split at sentence boundaries | Never cuts a sentence in half |
| **Paragraph-based** | Split at paragraph breaks | Good for documents with clear structure |
| **Recursive** | Split at large boundaries first, then smaller ones if a piece is still too long | Good for nested documents (sections, code) |
| **Semantic** | Split where the embedding similarity of neighboring sentences drops | Costs more, and the gain is not consistent |

**Semantic chunking is not a clear win.** [Qu et al., 2024](https://arxiv.org/abs/2410.13070) tested it on three retrieval tasks and concluded that its extra cost is "not justified by consistent performance gains" over fixed-size chunks.

**Overlap** repeats the end of one chunk at the start of the next, so an idea on the boundary is not lost. 10–20% is a common starting point, not a law: DPR and the original RAG paper used none. They cut Wikipedia into separate 100-word blocks (about 21 million), and DPR adds the article title to each one.

**Contextual retrieval** fixes chunks that make no sense alone. "The company's revenue grew by 3%" does not say which company or when. [Anthropic, 2024](https://www.anthropic.com/engineering/contextual-retrieval) has an LLM write 50–100 tokens of context for each chunk and adds them in front before indexing. In their tests, the share of relevant passages missing from the top 20 fell from 5.7% to 3.7% with contextual embeddings, to 2.9% when contextual BM25 was added, and to 1.9% with [[#Reranking|reranking]] on top.

## Sparse Retrieval (Matching Words)
---
**Sparse retrieval** scores a passage by the words it shares with the question. It is called sparse because the vector has one entry per vocabulary word, and almost all entries are zero.

**Inverse document frequency (idf)** gives rare words more weight:
$$
\text{idf}_t = \log \frac{N}{\text{df}_t}
$$
In plain words: a word found in every passage gets weight 0, because it does not help you choose.

<span style="color:rgb(255, 255, 0)"><b>BM25.</b></span> The standard word-matching score (SLP Eq. 11.12):
$$
\text{BM25}(q, d) = \sum_{t \in q} \underbrace{\log\frac{N}{\text{df}_t}}_{\text{rare words count more}} \cdot \underbrace{\frac{c(t,d)}{c(t,d) + k_1\left(1 - b + b\,\frac{|d|}{|d|_\text{avg}}\right)}}_{\text{word count, with limits}}
$$

![[rag_bm25_curves.png|700]]
*Left: the tenth copy of a word adds much less than the first; $k_1$ sets how fast this levels off. Right: the same three matches count for less in a longer passage; $b$ sets how strong this effect is.*

Typical values are $k_1 \in [1.2, 2]$ and $b = 0.75$. Some versions, including the CMU slides, multiply the numerator by $(k_1 + 1)$. That scales every score equally, so the ranking stays the same.

**Worked example.** SLP's question is "sweet love", with four tiny documents. With $\log_{10}$, $k_1 = 1.2$, $b = 0.75$:

| Document | BM25 | Why |
|---|---|---|
| "Sweet sweet nurse! Love?" | **0.185** | both words, "sweet" twice |
| "How sweet is love?" | 0.163 | both words, once each |
| "Sweet sorrow" | 0.064 | only the more common word |
| "Nurse!" | 0 | no match |

**Inverted index.** For each word, store the list of passages that contain it. A search then only touches passages that share a word with the question.

**The weakness** is <span style="color:rgb(255, 255, 0)">vocabulary mismatch</span>: if the question says "car" and the passage says "automobile", the match scores zero.

## Dense Retrieval (Matching Meaning)
---
**Dense retrieval** compares learned vectors instead of words, so different words with the same meaning can match. It is the idea of [[Word Embeddings]] applied to whole passages.

**Dense Passage Retrieval (DPR)** ([Karpukhin et al., 2020](https://arxiv.org/abs/2004.04906)) uses a <span style="color:rgb(255, 255, 0)">bi-encoder</span>: two BERT models, one for questions and one for passages. The [[CLS Token|CLS]] output is the embedding, and the score is a dot product:
$$
\mathbf q = \text{Enc}_Q(q), \qquad \mathbf d = \text{Enc}_P(d), \qquad s(q, d) = \mathbf q^\top \mathbf d
$$
The two sides never see each other, so all passage vectors can be computed in advance. If the vectors are scaled to length 1, the dot product equals cosine similarity.

**Training.** Pull the question toward a passage that answers it ($d^+$), and push it away from passages that do not ($d_j^-$):
$$
\mathcal{L} = -\log \frac{e^{s(q, d^+)}}{e^{s(q, d^+)} + \sum_j e^{s(q, d_j^-)}}
$$
This is the InfoNCE loss from [[Contrastive Learning]]. [[CLIP]] uses the same form, but in both directions (image → text and text → image) and with a learned temperature. DPR only goes from question to passage.

**Where the negatives come from** matters a lot. DPR's best model uses two kinds:
- **In-batch negatives**: the correct passages of the other questions in the batch. They are free, since they are already encoded. DPR uses batches of 128.
- **One hard negative**: a passage that BM25 ranks high but that does not contain the answer. It teaches the model that sharing words is not enough.

**Dense vs. sparse.** Neither always wins:

| Test | BM25 | DPR | Source |
|---|---|---|---|
| Natural Questions, top-20 accuracy | 59.1 | **78.4** | DPR Table 2 |
| SQuAD, top-20 accuracy | **68.8** | 63.2 | DPR Table 2 |
| BEIR, 18 datasets not trained on | baseline | 47.7% lower on average (nDCG@10) | [Thakur et al., 2021](https://arxiv.org/abs/2104.08663), Table 2 |

In plain words: dense retrieval is strong on data like its training data and can fail on new domains. BM25 needs no training and is a hard baseline to beat. It wins on SQuAD partly because annotators wrote those questions while looking at the passage, so they share many words. DPR is an early model, and other dense models in BEIR came much closer to BM25 (TAS-B: 2.8% lower).

## Hybrid Retrieval
---
**Hybrid retrieval** runs both searches and merges the results. Dense search finds paraphrases. BM25 finds exact strings such as names, part numbers or "error code TS-999".

The two scores are on different scales, so adding them needs tuning. **Reciprocal Rank Fusion (RRF)** ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)) avoids this by using only the positions in each list:
$$
\text{RRF}(d) = \sum_{r \,\in\, \text{rankings}} \frac{1}{60 + r(d)}
$$
where $r(d)$ is the position of $d$ in ranking $r$ (1 = best). The constant 60 comes from the paper, which found that its exact value is not critical.

**Example.** A passage ranked 3rd and 4th scores $\frac{1}{63} + \frac{1}{64} = 0.0315$. A passage ranked 1st in one list and missing from the other scores $\frac{1}{61} = 0.0164$. Being good in both lists beats being best in one.

## Reranking
---
**Reranking** is a second, slower look at a short list. The three designs below differ in when the question and the passage get to interact.

![[rag_retriever_types.png|750]]
*From left to right: more interaction between question and passage, better accuracy, higher cost.*

**Cross-encoder.** Feed the question and the passage together through one model, which outputs one score:
$$
s(q, d) = \text{CrossEncoder}([q;\, d])
$$
Every question token can attend to every passage token (see [[Attention]]), so the judgment is more precise. But nothing can be computed in advance: each pair needs its own run. That is fine for 50 passages and impossible for 21 million. [Nogueira & Cho, 2019](https://arxiv.org/abs/1901.04085) showed this with BERT and improved the previous best MS MARCO result by 27% (relative, MRR@10).

**Late interaction (ColBERT)** ([Khattab & Zaharia, 2020](https://arxiv.org/abs/2004.12832)) sits in between. It keeps one vector per token. For each question token, take its best match in the passage, then add these up:
$$
s(q, d) = \sum_{i} \max_{j}\; \mathbf q_i^\top \mathbf d_j
$$
Passage vectors can still be stored in advance. When reranking, it was over 170× faster than a BERT cross-encoder. The price is a bigger index.

**Typical setup**: retrieve about 50 with fast search, rerank with a cross-encoder, pass the top 5 to the LLM. On BEIR, BM25 + cross-encoder was the best system overall: 11% above BM25 on average, and better on 16 of 18 datasets.

## Fast Vector Search
---
**The problem.** Finding the best passage means comparing the question with every vector. 21 million passages × 768 dimensions × 4 bytes is about 65 GB to scan for each question. **Approximate nearest neighbor (ANN)** search checks only a small part, and accepts that it will sometimes miss a true match.

**Inverted file (IVF)** groups the vectors into cells with k-means. At search time, only the few cells closest to the question are scanned. The FAISS paper ([Johnson et al., 2017](https://arxiv.org/abs/1702.08734)) typically uses about $\sqrt N$ cells.

![[rag_ivf_search.png|420]]
*IVF on toy 2D data: scanning 2 of 9 cells compares 97 of 370 points. A true neighbor just across a cell border would be missed; scanning more cells lowers that risk and costs time.*

**HNSW** ([Malkov & Yashunin, 2016](https://arxiv.org/abs/1603.09320)) links each vector to its neighbors in a graph with several layers. The top layers have few points and long jumps; the bottom layer has all points. A search starts at the top and keeps moving to a closer neighbor, so its cost grows only logarithmically with $N$. <span style="color:rgb(0, 176, 240)">Like driving: highway first, then main roads, then small streets.</span> Lewis et al. used FAISS with HNSW.

**Product quantization (PQ)** compresses vectors: cut each one into pieces and store only the ID of the closest standard piece. It saves a lot of memory and loses some precision. It is often combined with IVF.

## The Original RAG Model
---
Lewis et al. treat the retrieved passage as a **latent variable**: nobody tells the model which passage is correct, so it averages over the top $k$, weighted by how much the retriever trusts each one. The retriever is DPR and the generator is BART-large (400M parameters):
$$
p_\eta(d \mid q) \propto \exp\big(\mathbf q^\top \mathbf d\big)
$$

**RAG-Sequence** uses one passage for the whole answer, then averages over passages:
$$
p_\text{Seq}(y \mid q) \approx \sum_{d \,\in\, \text{top-}k} p_\eta(d \mid q) \prod_{i=1}^{T} p_\theta(y_i \mid q, d, y_{1:i-1})
$$

**RAG-Token** averages at every token, so different tokens can lean on different passages:
$$
p_\text{Token}(y \mid q) \approx \prod_{i=1}^{T} \sum_{d \,\in\, \text{top-}k} p_\eta(d \mid q)\, p_\theta(y_i \mid q, d, y_{1:i-1})
$$

The only difference is the order of the sum and the product.

**Example.** The answer has two tokens, and each of two passages supports one of them. Both passages have weight 0.5. Passage 1 gives the tokens probabilities $(0.9, 0.1)$ and passage 2 gives $(0.1, 0.9)$.
- RAG-Sequence: $0.5 \cdot 0.09 + 0.5 \cdot 0.09 = 0.09$. No single passage supports the whole answer.
- RAG-Token: $(0.45 + 0.05)(0.05 + 0.45) = 0.25$. It can combine the two.

**How the retriever learns without labels.** Training minimizes $-\log p(y \mid q)$. For RAG-Sequence, using $\nabla p = p\,\nabla \log p$:
$$
\nabla_\eta \log p(y \mid q) = \sum_{d} \underbrace{\frac{p_\eta(d \mid q)\, p_\theta(y \mid q, d)}{p(y \mid q)}}_{p(d \,\mid\, q,\, y)} \nabla_\eta \log p_\eta(d \mid q)
$$
In plain words: the passages that helped most to produce the correct answer get their retrieval score pushed up. Only the question encoder and the generator are updated. The passage encoder stays fixed, otherwise all 21 million vectors would have to be recomputed.

**Results** (exact match on open Natural Questions):

| Model | Memory | NQ |
|---|---|---|
| T5-11B + SSM | weights only, 11B parameters | 36.6 |
| REALM | retrieval, extracts a span | 40.4 |
| DPR | retrieval, extracts a span | 41.5 |
| RAG-Token | retrieval, generates | 44.1 |
| **RAG-Sequence** | retrieval, generates | **44.5** |

Because RAG writes its answer instead of copying a span, it was right 11.8% of the time on NQ even when no retrieved passage contained the answer. A span-copying model would score 0% there.

**Retrieval collapse.** On some tasks, such as story generation, the retriever learned to return the same passages for every input. The generator then ignored them, and the model did no better than plain BART (App. H).

## Other Ways to Use Retrieved Text
---
The CMU lecture sorts methods by where the retrieved text enters the model:

| Where | Example | Trade-off |
|---|---|---|
| **Input** | RAG: paste into the prompt | No training needed; limited by context length |
| **Middle layers** | FiD, RETRO: cross-attention to the passages | Handles many passages; needs training |
| **Output** | kNN-LM: mix next-token probabilities | No training needed; helps on fewer tasks |

**Fusion-in-Decoder (FiD)** ([Izacard & Grave, 2020](https://arxiv.org/abs/2007.01282)) encodes each passage separately and combines them in the decoder:
1. Pair the question with each passage: `question: {q} title: {title} context: {d_i}`
2. Encode each pair on its own: $h_i = \text{Enc}(q, d_i)$
3. Concatenate the outputs: $H = [h_1; h_2; \ldots; h_k]$
4. The decoder cross-attends to all of $H$

Encoder cost grows linearly with the number of passages, not quadratically, because passages do not attend to each other. FiD-large reads 100 passages and reaches 51.4 on NQ, against 44.5 for RAG-Sequence.

**RETRO** ([Borgeaud et al., 2021](https://arxiv.org/abs/2112.04426)) retrieves for each chunk of text while generating, from a database of 2 trillion tokens. It performed comparably to GPT-3 on the Pile with 25× fewer parameters.

**kNN-LM** ([Khandelwal et al., 2019](https://arxiv.org/abs/1911.00172)) looks up similar past contexts, checks which token came next, and mixes that with the model's own prediction: $p = \lambda\, p_\text{kNN} + (1 - \lambda)\, p_\text{LM}$.

## Advanced RAG Patterns
---
**HyDE (Hypothetical Document Embeddings)** ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)). A short question does not look like the passage that answers it. So ask an LLM to write a made-up answer, embed that, and search with its vector. The made-up answer may contain wrong facts. That is acceptable, because it is only used to find real passages. On TREC DL19, this raised the untrained retriever Contriever from 44.5 to 61.3 nDCG@10 (BM25: 50.6).

**Self-RAG** ([Asai et al., 2023](https://arxiv.org/abs/2310.11511)). Plain RAG always retrieves, even when it is not needed. Self-RAG trains the model to output special **reflection tokens** that answer four questions: Should I retrieve? Is this passage relevant? Does it support what I wrote? Is my answer useful?

**Adaptive-RAG** ([Jeong et al., 2024](https://arxiv.org/abs/2403.14403)). A small classifier looks at how hard the question is, then picks no retrieval, one retrieval step, or several.

**GraphRAG** ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)). Top-$k$ search cannot answer questions about a whole collection, such as "What are the main themes?", because no single chunk contains the answer. GraphRAG works in two steps:
- *Indexing*: an LLM extracts entities and relations into a graph. The graph is split into groups of closely related entities (communities), and an LLM summarizes each group.
- *Answering*: each summary gives a partial answer, and the partial answers are merged into one.

An LLM judge preferred it to standard RAG for comprehensiveness in 72–83% of comparisons, on two datasets of about 1 and 1.7 million tokens. It is built for whole-collection questions, not for looking up one fact.

**Agentic RAG.** Search becomes a tool, and the LLM decides when to search, what to search for, and whether to search again. This suits **multi-hop** questions, where the second search depends on what the first one found. **Search-R1** ([Jin et al., 2025](https://arxiv.org/abs/2503.09516)) trains this with reinforcement learning ([[PPO]] or [[GRPO]]) and rewards only the final answer. Retrieved tokens are masked out of the loss, because the model did not write them. It improved on RAG baselines by 24% with Qwen2.5-7B.

## Minimal Implementation
---
Hybrid search, reranking and prompting. `embed`, `bm25_scores`, `cross_encoder` and `llm` stand for any models you choose.

```python
import numpy as np

def rrf(rankings, k=60):                       # merge ranked lists of chunk ids
    score = {}
    for ranking in rankings:
        for pos, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0) + 1 / (k + pos)
    return sorted(score, key=score.get, reverse=True)

# offline: once
chunks = [c for doc in docs for c in split(doc, n_words=100)]
D = embed(chunks)                              # (N, h), rows scaled to length 1

# online: for every question
def answer(q, n_first=50, n_final=5):
    dense  = np.argsort(-(D @ embed([q])[0]))[:n_first]
    sparse = np.argsort(-bm25_scores(q, chunks))[:n_first]
    cand   = rrf([dense, sparse])[:n_first]
    s      = [cross_encoder(q, chunks[i]) for i in cand]
    top    = [cand[j] for j in np.argsort(s)[::-1][:n_final]]
    ctx    = "\n".join(f"[{n}] {chunks[i]}" for n, i in enumerate(top, start=1))
    return llm(f"{ctx}\n\nAnswer using only the texts above. Cite as [n].\n"
               f"If they do not contain the answer, say so.\nQuestion: {q}")
```

## Evaluation
---
**Test the two parts separately.** A wrong answer has two possible causes: the right passage was not found (retrieval), or it was found and the model misused it (generation). The fixes are different.

**Retrieval metrics** need questions with known relevant passages:

| Metric | What it asks |
|---|---|
| **Recall@k** | What share of the relevant passages is in the top $k$? |
| **Precision@k** | What share of the top $k$ is relevant? |
| **MRR** | How high is the first relevant passage? Average of $1/\text{rank}$ |
| **nDCG@k** | Are the most relevant passages near the top? Used by BEIR |

$$
\text{nDCG@}k = \frac{\text{DCG@}k}{\text{DCG@}k \text{ of the perfect order}}, \qquad \text{DCG@}k = \sum_{i=1}^{k} \frac{\text{rel}_i}{\log_2(i+1)}
$$
where $\text{rel}_i$ is how relevant the passage at position $i$ is.

**Answer metrics.** With a reference answer, use exact match or token F1 (word overlap). Without one, **Ragas** ([Es et al., 2023](https://arxiv.org/abs/2309.15217)) uses an LLM as the judge:
- **Faithfulness**: split the answer into statements; what share is supported by the retrieved text?
- **Answer relevance**: does the answer address the question?
- **Context relevance**: what share of the retrieved sentences is needed?

Faithful does not mean true: an answer can match a retrieved passage that is itself wrong.

## Limitations
---
- **Retrieval errors**: if the top $k$ passages miss the answer, the LLM must fall back on its own memory, say it doesn't know, or hallucinate. Retrieval recall largely limits the quality of the whole system.
- **Lost in the middle**: models use the start and end of a long context better than the middle ([Liu et al., 2023](https://arxiv.org/abs/2307.03172)). With 20 or 30 passages and the answer in the middle, GPT-3.5-Turbo did worse in the worst case than with no passages at all (56.1%). So send fewer, better passages, with the best ones at the edges. These are 2023 models; test yours.
- **Distracting passages**: text that is on topic but wrong or irrelevant can mislead the model.
- **Latency**: embedding, search and reranking all add time before the first token.
- **Chunking artifacts**: a bad split separates a statement from the context it needs.
- **Prompt injection**: retrieved text goes into the prompt, so a document can carry hidden instructions. Treat retrieved text as data, not as commands.

## Relationship to Other Notes
---
- [[LLMs]] — RAG gives an LLM an outside memory without changing its weights; the retrieved text uses up context window and KV cache.
- [[Contrastive Learning]] — dense retrievers are trained with InfoNCE; in-batch and hard negatives play the same role as in SimCLR and MoCo.
- [[CLIP]] — the same two-encoder design, matching images with text instead of questions with passages.
- [[Word Embeddings]] — dense retrieval extends "similar meaning, nearby vectors" from words to whole passages.
- [[Attention]] — cross-encoders let question and passage attend to each other; FiD brings passages in through cross-attention.
- [[CoT Prompting]] — agentic RAG mixes reasoning steps with search steps.
- [[GRPO]] — one of the RL algorithms Search-R1 uses to train a model to search.
- [[BPE]] — chunk sizes and context limits are counted in its tokens.
