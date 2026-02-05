# BigGraphAligner rewritten to use AzureOpenAIEmbeddings directly
# No "late embedding" abstraction – just text → vector → tensor

import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import h5py
import networkx as nx
import numpy as np
import torch
from tqdm import tqdm

from torchbiggraph.converters.importers import TSVEdgelistReader, convert_input_data
from torchbiggraph.graph_storages import FORMAT_VERSION_ATTR, FORMAT_VERSION
from torchbiggraph.config import ConfigSchema, EntitySchema, RelationSchema
from torchbiggraph.train import train
from torchbiggraph.util import SubprocessInitializer

from langchain_openai import AzureOpenAIEmbeddings


class BigGraphAligner:
    def __init__(
        self,
        graphs: Dict[str, nx.DiGraph],
        dataset_name: str,
        azure_embedding_config_path: str,
        epochs: int = 100,
    ):
        # ---------------- Paths ----------------
        script_directory = Path(__file__).parent
        self.folder: Path = script_directory.parent.parent.parent / "data" / "artifacts" / "BigGraphAlignment_v1" / dataset_name / 'azure_embeddings'
        os.makedirs(f'{self.folder}', exist_ok=True)

        self.graphs = graphs
        self.dataset_name = dataset_name
        self.epochs = epochs

        # ---------------- Azure Embeddings ----------------
        with open(azure_embedding_config_path) as f:
            data = json.load(f)

        self.azure_embeddings = AzureOpenAIEmbeddings(
            deployment=data["EMBEDDING_MODEL_NAME"],
            openai_api_key=data["AZURE_EMBED_OPENAI_API_KEY"],
            azure_endpoint=data["AZURE_EMBED_ENDPOINT"],
            openai_api_type="azure",
            chunk_size=2048,
        )

        # infer embedding dimension once
        self.embedding_dim = len(self.azure_embeddings.embed_query("test"))

        self.entity_index = {}
        self.relation_index = {}

        self.prepare()
        self.train()
        self.build_index()

    # ------------------------------------------------------------------
    # PREPARE DATA + INITIAL EMBEDDINGS
    # ------------------------------------------------------------------

    def prepare(self):
        init_path = self.folder / "init"
        os.makedirs(init_path, exist_ok=True)

        init_file = init_path / "embeddings_entity_0.v0.h5"
        if init_file.exists():
            print("Already prepared")
            return

        entities, relations, triples = {}, {}, set()

        for G in tqdm(self.graphs.values(), desc="Processing graphs"):
            for src, dst, edge in G.edges(data=True):
                rel_id = edge["id"]
                rel_label = edge["label"]

                entities[src] = G.nodes[src]["label"]
                entities[dst] = G.nodes[dst]["label"]
                relations[rel_id] = rel_label
                triples.add((src, rel_id, dst))

        entity_list = sorted(entities.items(), key=lambda x: int(x[0][1:]))
        relation_list = sorted(relations.items(), key=lambda x: int(x[0][1:]))
        triples_list = sorted(triples, key=lambda x: (int(x[0][1:]), int(x[1][1:]), int(x[2][1:])))

        # ---------------- Write CSVs ----------------
        with open(self.folder / "graph_edges.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["Subject", "Predicate", "Object"])
            writer.writerows(triples_list)

        with open(self.folder / "entities.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Label"])
            writer.writerows(entity_list)

        with open(self.folder / "relations.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Label"])
            writer.writerows(relation_list)

        # ---------------- Embed entities (batch) ----------------
        labels = [label for _, label in entity_list]
        batch_size = 128
        dataset = np.zeros((len(labels), self.embedding_dim), dtype=np.float32)

        for start in tqdm(range(0, len(labels), batch_size), desc="Embedding entities"):
            batch = labels[start : start + batch_size]
            embs = self.azure_embeddings.embed_documents(batch)
            dataset[start : start + len(batch)] = np.array(embs, dtype=np.float32)

        with h5py.File(init_file, "w") as hf:
            hf.create_dataset("embeddings", data=dataset, dtype=np.float32)
            hf.attrs[FORMAT_VERSION_ATTR] = FORMAT_VERSION

    # ------------------------------------------------------------------
    # TRAIN PYTORCH-BIGGRAPH
    # ------------------------------------------------------------------

    def train(self):
        ckpt = self.folder / "model_checkpoint" / f"embeddings_entity_0.v{self.epochs}.h5"
        if ckpt.exists():
            print("Already trained")
            return

        config = ConfigSchema(
            entity_path=str(self.folder),
            entities={"entity": EntitySchema(num_partitions=1)},
            relations=[RelationSchema(name="edge", lhs="entity", rhs="entity", operator="diagonal")],
            init_path=str(self.folder / "init"),
            dynamic_relations=True,
            dimension=self.embedding_dim,
            global_emb=False,
            loss_fn="logistic",
            comparator="dot",
            workers=4,
            num_epochs=self.epochs,
            batch_size=500,
            lr=0.01,
            edge_paths=[str(self.folder / "edges")],
            checkpoint_path=str(self.folder / "model_checkpoint"),
        )

        convert_input_data(
            entity_configs=config.entities,
            relation_configs=config.relations,
            entity_path=config.entity_path,
            edge_paths_out=config.edge_paths,
            edge_paths_in=[self.folder / "graph_edges.csv"],
            edgelist_reader=TSVEdgelistReader(lhs_col=0, rel_col=1, rhs_col=2, delimiter=','),
            dynamic_relations=True,
        )

        train(config, subprocess_init=SubprocessInitializer())

    # ------------------------------------------------------------------
    # BUILD LOOKUP INDICES
    # ------------------------------------------------------------------

    def build_index(self):
        with h5py.File(
            self.folder / "model_checkpoint" / f"embeddings_entity_0.v{self.epochs}.h5",
            "r",
        ) as hf:
            trained = hf["embeddings"][:]

        with open(self.folder / "entities.csv") as f:
            reader = csv.reader(f)
            next(reader)
            for i, (eid, _) in enumerate(reader):
                self.entity_index[eid] = torch.tensor(trained[i])

        with open(self.folder / "relations.csv") as f:
            reader = csv.reader(f)
            next(reader)
            for rid, label in reader:
                vec = self.azure_embeddings.embed_query(label)
                self.relation_index[rid] = torch.tensor(vec, dtype=torch.float32)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def node_embedding(self, entity_id: str) -> torch.Tensor:
        return self.entity_index[entity_id]

    def edge_embedding(self, relation_id: str) -> torch.Tensor:
        return self.relation_index[relation_id]
    
    def node_embedding_batch(self, entity_ids: List[str]) -> torch.Tensor:
        """
        Returns a tensor of shape (len(entity_ids), embedding_dim)
        """
        return torch.stack([self.entity_index[eid] for eid in entity_ids], dim=0)

    def edge_embedding_batch(self, relation_ids: List[str]) -> torch.Tensor:
        """
        Returns a tensor of shape (len(relation_ids), embedding_dim)
        """
        return torch.stack([self.relation_index[rid] for rid in relation_ids], dim=0)
