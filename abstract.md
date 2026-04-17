# Abstract

**Title:** ProTruth: A Neuro-Symbolic Agentic Framework for Explainable Fake News Detection via Graph-Guided Reasoning and Semantic Entropy

**Abstract:**
The proliferation of AI-generated misinformation necessitates detection systems that transcend simple binary classification. This project presents **ProTruth**, a novel **Neuro-Symbolic Agentic Framework** designed to detect and explain multimodal fake news with unprecedented reliability. Unlike traditional black-box models, ProTruth integrates **Graph Retrieval-Augmented Generation (GraphRAG)** to construct dynamic knowledge graphs and **Granular Fact-Level Provenance** to trace the historical reliability of sources down to individual record links.

**Methodology & Technologies:**
The system is built upon a hybrid architecture combining **BERT-based** text encoders for semantic embedding and **ResNet-50** for visual feature extraction. These are orchestrated by a **Multi-Agent System (MAS)** powered by **LangChain** and **DSPy**, which optimizes prompting strategies dynamically. The core verification engine employs **NetworkX** to construct in-memory reasoning graphs from real-time web search results (via **Google Search API**), maintaining a deep-linked ledger of historical fact-checks for every analyzed source.

**Datasets:**
The model was trained and validated on benchmark datasets including **LIAR** (12.8k labeled short statements) and **ISOT** (45k real/fake news articles) and **CoAID** (COVID-19 healthcare misinformation), achieving superior robustness in cross-domain generalization tests.

**Multi-Agent Workflow:**
The architecture operates through a distinct four-stage pipeline:

1. **Decomposition Agent:** Breaks down complex claims into atomic sub-queries.
2. **Retrieval & Graph Agent:** Fetches external evidence and constructs a knowledge graph ($G=(V,E)$) to identify logical contradictions.
3. **Adversarial Debate Team:** Two specialized agents—a "Prosecutor" (seeking falsification) and a "Defender" (seeking corroboration)—engage in a dialectical process.
4. **Judge Agent (LLM):** Synthesizes the debate and graph paths into a final verdict with a **Semantic Entropy** confidence score.

This approach ensures that the final output is not merely a predicted label but a verifiable, step-by-step logical proof of authenticity.

**Keywords:** Fake News Detection, Neuro-Symbolic AI, GraphRAG, Semantic Entropy, Explainable AI (XAI), Multi-Agent Systems.
