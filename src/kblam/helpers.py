import numpy as np
import json
from tqdm import tqdm
from langchain_openai import AzureOpenAIEmbeddings

def get_embedding_model(data):
    return AzureOpenAIEmbeddings(
            deployment=data["EMBEDDING_MODEL_NAME"],
            openai_api_key=data["AZURE_EMBED_OPENAI_API_KEY"],
            azure_endpoint=data["AZURE_EMBED_ENDPOINT"],
            #openai_api_version=data["OPENAI_API_VERSION"],
            openai_api_type="azure",
            chunk_size= 2048
        )

def compute_embeddings(
    dataset: list, part: str, cred_data: json, batch_size: int = 100
) -> np.ndarray:
    """Compute embeddings for the given dataset in batches using azure_embeddings.embed_documents()."""
    embeddings = []
    all_elements = []
    azure_embeddings=get_embedding_model(cred_data)
    # Collect the text to embed
    for entity in dataset:
        if part == "key_string":
            all_elements.append(entity.key_string)
        elif part == "description":
            all_elements.append(entity.description)
        else:
            raise ValueError(f"Part {part} not supported.")

    # Process in batches
    chunks = [
        all_elements[i : i + batch_size]
        for i in range(0, len(all_elements), batch_size)
    ]

    for chunk in tqdm(chunks):
        # Call embed_documents ONCE per batch
        batch_embeddings = azure_embeddings.embed_documents(chunk)
        embeddings.extend(batch_embeddings)

    embeddings = np.array(embeddings)
    print(f"Embedding shape: {embeddings.shape}")
    assert len(embeddings) == len(all_elements)
    return embeddings