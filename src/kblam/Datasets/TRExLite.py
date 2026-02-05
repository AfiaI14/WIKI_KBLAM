from datasets import GeneratorBasedBuilder, SplitGenerator, Split, BuilderConfig, DatasetInfo
from datasets.features import Features, Value, Sequence
from typing import List, Dict, Any
import os
import json


class TRExLite(GeneratorBasedBuilder):
    """
    A custom DatasetBuilder that loads the TREx dataset from JSON files.
    First tries to download from URL, falls back to local folder if download fails.
    The dataset is divided into train (80%), validation (10%), and test (10%) splits.
    """
    VERSION = "1.0.0"
    
    # Default local folder path (can be overridden via environment variable)
    DEFAULT_LOCAL_PATH = os.getenv(
        "TREX_LOCAL_PATH",
        os.path.expanduser("~/.cache/huggingface/datasets/TREx_extracted")
    )
    
    BUILDER_CONFIGS = [
        BuilderConfig(
            name="default",
            version=VERSION,
            description="A Large Scale Alignment of Natural Language with Knowledge Base Triples."
        )
    ]
    
    DEFAULT_CONFIG_NAME = "default"

    def _info(self) -> DatasetInfo:
        """
        Specifies the datasets.DatasetInfo object.
        """
        return DatasetInfo(
            features=Features({
                "docid": Value("string"),
                "title": Value("string"),
                "text": Value("string"),
                "uri": Value("string"),
                "words_boundaries": Sequence(Sequence(Value("int32"))),
                "sentences_boundaries": Sequence(Sequence(Value("int32"))),
                "triples": [{
                    "sentence_id": Value("int32"),
                    "subject": {
                        "boundaries": Sequence(Value("int32")),
                        "surfaceform": Value("string"),
                        "uri": Value("string"),
                        "annotator": Value("string")
                    },
                    "predicate": {
                        "boundaries": Sequence(Value("int32")),
                        "surfaceform": Value("string"),
                        "uri": Value("string"),
                        "annotator": Value("string")
                    },
                    "object": {
                        "boundaries": Sequence(Value("int32")),
                        "surfaceform": Value("string"),
                        "uri": Value("string"),
                        "annotator": Value("string")
                    },
                    "dependency_path": Value("string"),
                    "confidence": Value("float32"),
                    "annotator": Value("string")
                }],
                "entities": [{
                    "boundaries": Sequence(Value("int32")),
                    "surfaceform": Value("string"),
                    "uri": Value("string"),
                    "annotator": Value("string")
                }]
            })
        )

    def _find_json_dir(self, base_dir: str):
        """
        Find the directory containing JSON files (might be nested in subdirectories).
        """
        # Check if JSON files are in the base directory
        if os.path.isdir(base_dir):
            base_files = os.listdir(base_dir)
            json_in_base = [f for f in base_files if f.endswith('.json')]
            
            if json_in_base:
                return base_dir
            
            # Search in subdirectories
            for root, dirs, files in os.walk(base_dir):
                json_files = [f for f in files if f.endswith('.json')]
                if json_files:
                    return root
        
        return None

    def _split_generators(self, dl_manager: Any) -> List[SplitGenerator]:
        """
        Downloads the data and defines splits of the data.
        
        Strategy:
        1. First, try to download from URL using dl_manager
        2. If that fails, use local folder path (from environment variable or default)

        Args:
            dl_manager: datasets.download.DownloadManager object

        Returns:
            List of SplitGenerator objects for each data split.
        """
        data_dir = None
        
        # Strategy 1: Try downloading from URL
        try:
            print("[TRExLite] Attempting to download from URL...")
            urls = {"data": "https://figshare.com/ndownloader/files/8768701"}
            download_dir = dl_manager.download_and_extract(urls)
            data_dir = download_dir["data"]
            print(f"[TRExLite] Successfully downloaded and extracted to: {data_dir}")
            
        except Exception as e:
            print(f"[TRExLite] URL download failed: {e}")
            print("[TRExLite] Falling back to local folder...")
            
            # Strategy 2: Use local folder
            local_path = os.path.expanduser(self.DEFAULT_LOCAL_PATH)
            
            if os.path.exists(local_path):
                print(f"[TRExLite] Using local folder: {local_path}")
                # Find the actual directory containing JSON files (might be nested)
                json_dir = self._find_json_dir(local_path)
                
                if json_dir:
                    data_dir = json_dir
                    print(f"[TRExLite] Found JSON files in: {data_dir}")
                else:
                    raise FileNotFoundError(
                        f"[TRExLite] No JSON files found in {local_path} or its subdirectories"
                    )
            else:
                raise FileNotFoundError(
                    f"\n{'='*70}\n"
                    f"[TRExLite] Both download and local fallback failed!\n\n"
                    f"URL download error: {e}\n"
                    f"Local folder not found at: {local_path}\n\n"
                    f"Please either:\n"
                    f"  1. Check your internet connection and retry\n"
                    f"  2. Download manually and extract to: {local_path}\n"
                    f"  3. Set environment variable: export TREX_LOCAL_PATH=/path/to/extracted/data\n"
                    f"\nDownload from: https://figshare.com/ndownloader/files/8768701\n"
                    f"{'='*70}\n"
                )
        
        if not data_dir:
            raise Exception("[TRExLite] Failed to obtain data directory")
        
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={
                    "data_dir": data_dir,
                    "split": "train",
                },
            ),
            SplitGenerator(
                name=Split.VALIDATION,
                gen_kwargs={
                    "data_dir": data_dir,
                    "split": "validation",
                },
            ),
            SplitGenerator(
                name=Split.TEST,
                gen_kwargs={
                    "data_dir": data_dir,
                    "split": "test",
                },
            ),
        ]

    def _generate_examples(self, data_dir: str, split: str) -> Dict[str, Any]:
        """
        Generates examples for the dataset splits.

        Args:
            data_dir: Path to the directory containing JSON data files.
            split: Name of the split ('train', 'validation', 'test').

        Yields:
            Examples for the given split.
        """
        # Find all JSON files (including in subdirectories)
        json_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith('.json'):
                    json_files.append(os.path.join(root, file))
        
        if not json_files:
            raise ValueError(f"No JSON files found in {data_dir}")
        
        all_data_points = []

        # Accumulate all data points from all JSON files
        for file_path in sorted(json_files):
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    data_list = json.load(file)
                    
                    # Handle both list and single object formats
                    if isinstance(data_list, list):
                        all_data_points.extend(data_list)
                    else:
                        all_data_points.append(data_list)
                        
            except json.JSONDecodeError as e:
                print(f"[TRExLite] Warning: Error reading {os.path.basename(file_path)}: {e}")
                continue
            except Exception as e:
                print(f"[TRExLite] Warning: Unexpected error reading {os.path.basename(file_path)}: {e}")
                continue

        total_data_points = len(all_data_points)
        
        if total_data_points == 0:
            raise ValueError("No data points loaded from JSON files")

        # Split the data: 80% train, 10% validation, 10% test
        train_idx = int(0.8 * total_data_points)
        validation_idx = train_idx + int(0.1 * total_data_points)

        if split == "train":
            selected_data_points = all_data_points[:train_idx]
        elif split == "validation":
            selected_data_points = all_data_points[train_idx:validation_idx]
        elif split == "test":
            selected_data_points = all_data_points[validation_idx:]
        else:
            raise NotImplementedError(f"Split {split} not implemented.")

        for idx, data in enumerate(selected_data_points):
            key = data.get("uri", f"{split}_{idx}")
            yield key, data