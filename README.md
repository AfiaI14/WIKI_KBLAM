# A STUDY OF REAL-WORLD STRUCTURAL KNOWLEDGE BASE INTEGRATION METHODS IN KBLAM AND THEIR IMPACT ON LLM RESPONSE PERFORMANCE

This repository contains the code for the thesis project “A STUDY OF REAL-WORLD STRUCTURAL KNOWLEDGE BASE INTEGRATION METHODS IN KBLAM AND THEIR IMPACT ON LLM RESPONSE PERFORMANCE”. It builds Wikidata‑based knowledge bases from the T‑REx family of datasets and trains KBLAM models with different knowledge representations (triples, text‑embedded star graphs, graph‑embedded star graphs).

Below is a minimal guide to reproduce the main data and graph‑embedding pipeline.

---

## Repository Overview

Key top‑level folders and scripts:[file:89]

- `data/` – Raw and processed artifacts (T‑REx, T‑REx Star, T‑REx Bite, graph embeddings).  
- `dataset_1_triplet_KB/` – Notebooks to build and train on the **triple‑based** KB.  
- `dataset_2_text_embedded_key_KB/` – Notebooks for the **text‑embedded star‑graph** KB.  
- `dataset_2_graph_embedded_key_KB/` – Notebooks for the **graph‑embedded star‑graph** KB.  
- `src/kblam/` – Core library: dataset classes, graph query engine, KBLAM training and helpers.  
- `1_generate_TREx.py` – Convert original T‑REx into a Hugging Face Dataset.  
- `2_generate_TRExStar.py` – Build T‑REx Star (Wikidata neighbourhood subgraphs).  
- `3_generate_TRExBite.py` – Build T‑REx Bite (sentence‑level next‑token data).  
- `4_graph_embedding_training.py` – Train global graph embeddings with PyTorch‑BigGraph.[file:89]

---

## 0. Setup

Running the full pipeline is resource‑intensive.[file:89]

- **Python:** 3.11  
- **GPU:** A100‑class or better, with **≥ 80GB VRAM** recommended for full‑scale experiments.  

### Environment Setup
Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
### Credentials Setup

Create the following credentials file:

```bash
../data/credentials/credentials_azure.json
```
With the format:
```bash
{
"AZURE_ENDPOINT": "",
"OPENAI_API_VERSION": "",
"OPENAI_API_TYPE": "",
"OPENAI_API_KEY": "",
"EMBEDDING_MODEL_NAME": "",
"AZURE_EMBED_OPENAI_API_KEY": "",
"AZURE_EMBED_ENDPOINT": ""
}
```
This file is required for embedding generation and downstream training stages.

## 1. Generate T-REx Dataset

The first step is to generate the T-REx dataset in HuggingFace datasets format.
```bash
python3 1_generate_TREx.py
```
This creates the T-REx dataset class. 
- Implementation: src/Datasets/Trex.py.
- Produces two variants:
  - Full dataset (TREx).
  - Lite dataset (TRExLite) – a subset for quick experiments.

## 2. Generate T-REx Star
In this step, we enrich T-REx with local Wikidata subgraphs around each entity, producing the T-REx Star dataset.
```bash
python3 2_generate_TRExStar.py --dataset_name TRExStarLite --version 1 --edge_limit 1
```
### Key Arguments
- dataset_name: Choose between full or lite versions (e.g., TRExStarLite)
- edge_limit: Maximum number of neighboring edges per entity
### Note
- The script spawns 8 parallel workers to query Wikidata.
- Increasing the number of workers may cause rate limiting or IP blocking.
- To extract full neighborhoods, set edge_limit to a large value (e.g., 10000).
When edges are limited, neighbors are prioritized using PageRank scores, which are automatically downloaded from AWS.
### Output
The generated artifacts are stored under:
```bash
data/artifacts/TRExStarLite/
```
This includes JSON files of extracted subgraphs.


## 3. Generate T-REx Bite
The T-REx Bite dataset is designed for next-token prediction tasks using Wikipedia abstracts.
```bash
python3 3_generate_TRExBite.py --dataset_name TRExBiteLite --version 1
```
This step extracts sentences based on predefined criteria and is computationally lightweight.
### Key Arguments
- dataset_name: Choose between full or lite versions (e.g., TRExBiteLite)

### Output
The generated artifacts are stored under:
```bash
data/artifacts/TRExBiteLite/
```
This includes CSV files with extracted sentences.

## 4. Graph Embedding Training

This stage performs global graph alignment using PyTorch BigGraph, producing vector embeddings for Wikidata entities. This step should be executed from: "dataset_2_graph_embedded_key_KB/02_graph_embedded_key_KB_construction.ipynb"


```bash
~/.conda/envs/new_env/bin/python ../4_graph_embedding_training.py \
--dataset_name TRExStarLite \
--credential_path '../data/credentials/credentials_azure.json' \
--gpu 1
```
### Key Arguments
- dataset_name – TRExStarLite or TRExStar.
- credential_path – optional path to credentials if artifacts are stored in the cloud.
- gpu – GPU index.

### Output Directory
```bash
/data/artifacts/BigGraphAlignment_v1/TRExStarLite/azure_embeddings
```
Core checkpoint file:

```bash
model_checkpoint/model.v100.h5
```
This HDF5 file stores entity embeddings that serve as graph‑embedded keys in Dataset‑2 Variant‑2.

## 5. Knowledge Base Construction & Training

After generating datasets and embeddings, you can construct and train the different KB variants via the provided notebooks.

### 5.1 Dataset‑1: Triple‑Based KB

**Folder:** `dataset_1_triplet_KB/`

- `01_data_filtering.ipynb` – Pre-process T-REx Bite for KB construction.  
- `02_instruction_qa_creation.ipynb` – Create QA pairs for evaluation.  
- `03_triplet_based_knowledge_base_construction.ipynb` – Build the triple-based KB and encode keys/values.  
- `04_triplet_KB_training.ipynb` – Train KBLAM with the triple-based KB.  
- `eval_1B_model.ipynb`, `eval_8B_model.ipynb` – Evaluate 1B and 8B backbones.

### 5.2 Dataset‑2 Variant‑1: Text‑Embedded Star‑Graph KB

**Folder:** `dataset_2_text_embedded_key_KB/`

- `01_data_filtering.ipynb` – Prepare T-REx Star data.  
- `02_instruction_qa_creation.ipynb` – Create QA pairs for star-graph entities.  
- `03_text_embedded_key_KB_construction.ipynb` – Build text-embedded star-graph keys and values using sentence embeddings.  
- `04_text_embedded_key_KB_training.ipynb` – Train KBLAM with text-embedded keys.  
- `text_embedded_key_KB_eval_1B_model.ipynb`, `text_embedded_key_KB_eval_8B_model.ipynb` – Evaluate 1B and 8B models.

### 5.3 Dataset‑2 Variant‑2: Graph‑Embedded Star‑Graph KB

**Folder:** `dataset_2_graph_embedded_key_KB/`

- `01_instruction_qa_generation.ipynb` – Generate QA data for graph-based experiments.  
- `02_graph_embedded_key_KB_construction.ipynb` –  
  - Load PBG embeddings from `BigGraphAlignment_v1`  
  - Construct graph-embedded keys  
  - Embed natural-language subgraph summaries as values  
- `03_graph_embedded_key_KB_training.ipynb` – Train KBLAM with graph-embedded keys.  
- `eval_graphtext_small_model.ipynb`, `eval_graphtext_big_model.ipynb` – Evaluate different backbones.


## References:

- Wang, X., Isazawa, T., Mikaelyan, L., & Hensman, J. (2025). *KBLaM: Knowledge Base Augmented Language Model* (Code repository). Microsoft. GitHub: https://github.com/microsoft/KBLaM

- Barmettler, J. (2025). *ConceptFormer: Towards Efficient Use of Knowledge-Graph Embeddings in Large Language Models* (Code repository). GitHub: https://github.com/joelbarmettlerUZH/ConceptFormer






