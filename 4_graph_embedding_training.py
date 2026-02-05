import argparse

import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from src.kblam.Datasets.TRExStar import TRExStar
from src.kblam.Datasets.TRExStarLite import TRExStarLite
from src.kblam.Datasets.factory import trex_star_graphs_factory
# from src.GraphAligner.BigGraphAligner import BigGraphAligner
from src.kblam.GraphAligner.BigGraphAligner_text_embedding import BigGraphAligner

#from src.LLM.GPT2 import GPT2
#from src.LLM.Llama2 import Llama2

parser = argparse.ArgumentParser(description='Process dataset parameters.')
parser.add_argument('--dataset_name', type=str, default='TRExStarLite',
                    help='Name of the dataset to generate (TRExStar or TRExStarLite)')
parser.add_argument('--credential_path', type=str, default='../data/credentials/credentials_azure.json',
                    help='Credentials of the embedding model')
parser.add_argument('--gpu', type=int, default=-1,
                    help='Index of GPU to use')

args = parser.parse_args()
DATASET_NAME = args.dataset_name
CRED_PATH = args.credential_path
GPU = args.gpu

if __name__ == "__main__":
    #device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() and GPU > -1 else "cpu")
    torch.cuda.empty_cache()
    # device = torch.device("cuda" if torch.cuda.is_available() and GPU > -1 else "cpu")
    device='cuda'
     
    if DATASET_NAME == "TRExStarLite":
        builder = TRExStarLite()
    elif DATASET_NAME == "TRExStar":
        builder = TRExStar()
    else:
        raise ValueError(f"Unknown dataset {DATASET_NAME}")

    if not builder.info.splits:
        builder.download_and_prepare()

    dataset = builder.as_dataset(split='all')

    graphs = trex_star_graphs_factory(DATASET_NAME)
    graph_aligner = BigGraphAligner(graphs, DATASET_NAME,CRED_PATH)

    print(f"Entities: {len(graph_aligner.entity_index)}")
    print(f"Relations: {len(graph_aligner.relation_index)}")
