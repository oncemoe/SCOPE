# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial
from typing import Any, Callable

import torch

from datasets import Dataset, load_dataset
from datasets.distributed import split_dataset_by_node
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import JobConfig
from torchtitan.datasets import DatasetConfig
from torchtitan.tools.logging import logger


def _load_c4_dataset(dataset_path: str, split: str):
    """Load C4 dataset with default configuration."""
    return load_dataset(dataset_path, name="en", split=split, streaming=True)


def _process_c4_text(sample: dict[str, Any]) -> str:
    """Process C4 dataset sample text."""
    return sample["text"]


def _process_sample(sample: dict[str, Any], key="text") -> str:
    """Select text from sample by key"""
    return sample[key]

def _load_cm_dataset(dataset_path: str, split: str):
    """Load C4 dataset with default configuration."""
    return load_dataset(dataset_path, split=split, streaming=True)

_process_sample_content = partial(_process_sample, key="content")

from datasets import interleave_datasets
from pathlib import Path
import os
DATA_BASE = os.environ.get("TORCHTITAN_DATA_PATH", "./data")
DATA_PATH = {
    "SlimPajama": f"{DATA_BASE}/SlimPajama-627B", # text
    "Starcoder": f"{DATA_BASE}/starcoderdata",    # content
    "OpenWebText": f"{DATA_BASE}/openwebtext",
    "RefinedWeb": f"{DATA_BASE}/falcon-refinedweb", # content
    "PG19": f"{DATA_BASE}/pg19_parquet",            # text
    "LONG": f"{DATA_BASE}/long_context_data",            # text
    "STACK": f"{DATA_BASE}/the_stack_python",            # content
}
VAL_SIZE = 1_000_000 # 7,992,753 in total


def filter_github_from_slimpajama(sample):
    return sample["meta"]["redpajama_set_name"] != "RedPajamaGithub"


def _load_refinedweb_dataset(path: str, split: str, seed=42):
    refinedweb_columns_to_remove = ['url', 'timestamp', 'dump', 'segment', 'image_urls']
    ds_rw = (
        load_dataset(DATA_PATH["RefinedWeb"], split="train", streaming=True)
        .filter(lambda example: len(example['content'].strip()) >= 10)
        .remove_columns(refinedweb_columns_to_remove)
        .shuffle(seed=seed, buffer_size=10_000)
    )
    logger.info(f"Created RefinedWeb dataset.")
    return ds_rw


def _load_long_en_dataset(path: str, split: str, seed=42):
    """
    一个特殊的加载器，用于加载、混合 Refinedweb 和 Starcoder 数据集。
    """
    refinedweb_columns_to_remove = ['url', 'timestamp', 'dump', 'segment', 'image_urls']

    def normalize_content_columns(sample):
        # 将不同的列名统一为 'content'
        return {"content": sample["text"]}
    
    # 1. 加入一部分预训练基础数据集 30%
    refinedweb_ds = (
        load_dataset(DATA_PATH["RefinedWeb"], split="train", streaming=True)
        .filter(lambda example: len(example['content'].strip()) >= 10)
        .remove_columns(refinedweb_columns_to_remove)
        .shuffle(seed=seed, buffer_size=10_000)
    )
    
    # 2. 加入一部分长文本数据集 60%
    long_text_ds = (
        load_dataset(DATA_PATH["LONG"], split='train', streaming=True)
        .map(normalize_content_columns)
        .filter(lambda example: len(example['content'].strip()) >= 512)
        .shuffle(seed=seed, buffer_size=10_000)
    )

    # 3. 加入一部分长代码数据集 10%
    long_code_ds = (
        load_dataset(DATA_PATH["STACK"], split=split, streaming=True)
        .filter(lambda example: len(example['content'].strip()) >= 512)
        .shuffle(seed=seed, buffer_size=10_000)
    )

    all_datasets = [refinedweb_ds, long_text_ds, long_code_ds]
    all_probabilities = [0.3, 0.6, 0.1]

    # 3. 将所有数据集和它们对应的全局概率，用一次调用混合起来
    mixed_ds = interleave_datasets(
        all_datasets,
        probabilities=all_probabilities,
        seed=seed,
        stopping_strategy="first_exhausted" # 明确指定策略
    )
    
    logger.info(f"Created a flattened interleaved dataset with {len(all_datasets)} sources.")
    return mixed_ds


# Add your dataset here - more information at docs/datasets.md
DATASETS = {
    "c4": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_test": DatasetConfig(
        path="tests/assets/c4_test",
        loader=lambda path: load_dataset(path, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_validation": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="validation"),
        sample_processor=_process_c4_text,
    ),
    "refinedweb": DatasetConfig(
        path=DATA_PATH["RefinedWeb"],
        loader=partial(_load_refinedweb_dataset, split="train"),
        sample_processor=_process_sample_content,
    ),
    "long_en": DatasetConfig(
        path="ignored mixed path",
        loader=partial(_load_long_en_dataset, split="train"),
        sample_processor=_process_sample_content,
    ),
    "climbmix": DatasetConfig(
        path="~/.cache/nanochat/base_data_climbmix",
        loader=partial(_load_cm_dataset, split="train"),
        sample_processor=_process_c4_text,
    ),
}


def _validate_dataset(
    dataset_name: str, dataset_path: str | None = None
) -> tuple[str, Callable, Callable]:
    """Validate dataset name and path."""
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Dataset {dataset_name} is not supported. "
            f"Supported datasets are: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    path = dataset_path or config.path
    logger.info(f"Preparing {dataset_name} dataset from {path}")
    return path, config.loader, config.sample_processor


class HuggingFaceDataset(IterableDataset, Stateful):
    def __init__(
        self,
        dataset_name: str,
        dataset_path: str | None,
        tokenizer: BaseTokenizer,
        seq_len: int = 2048,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        # Force lowercase for consistent comparison
        dataset_name = dataset_name.lower()

        path, dataset_loader, text_processor = _validate_dataset(
            dataset_name, dataset_path
        )
        ds = dataset_loader(path)

        self.dataset_name = dataset_name
        self._data = split_dataset_by_node(ds, dp_rank, dp_world_size)
        self._tokenizer = tokenizer
        self.seq_len = seq_len
        self.infinite = infinite
        self._text_processor = text_processor

        # Variables for checkpointing
        self._sample_idx = 0
        self._token_buffer: list[int] = []

    def _get_data_iter(self):
        # For map-style datasets, resume by skipping to the correct index
        # For iterable-style datasets, the underlying iterator already points to the correct index
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            else:
                return iter(self._data.skip(self._sample_idx))

        return iter(self._data)

    def __iter__(self):
        max_buffer_token_len = 1 + self.seq_len

        while True:
            for sample in self._get_data_iter():
                # Use the dataset-specific text processor
                sample_text = self._text_processor(sample)
                sample_tokens = self._tokenizer.encode(
                    sample_text, add_bos=True, add_eos=True
                )
                self._token_buffer.extend(sample_tokens)
                self._sample_idx += 1

                while len(self._token_buffer) >= max_buffer_token_len:
                    x = torch.LongTensor(self._token_buffer[:max_buffer_token_len])
                    # update tokens to the remaining tokens
                    self._token_buffer = self._token_buffer[max_buffer_token_len:]
                    input = x[:-1]
                    label = x[1:]
                    yield {"input": input}, label

            if not self.infinite:
                logger.warning(f"Dataset {self.dataset_name} has run out of data")
                break
            else:
                # Reset offset for the next iteration
                self._sample_idx = 0
                logger.warning(f"Dataset {self.dataset_name} is being re-looped")
                # Ensures re-looping a dataset loaded from a checkpoint works correctly
                if not isinstance(self._data, Dataset):
                    if hasattr(self._data, "set_epoch") and hasattr(
                        self._data, "epoch"
                    ):
                        self._data.set_epoch(self._data.epoch + 1)

    def load_state_dict(self, state_dict):
        self._token_buffer = state_dict["token_buffer"]

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
        else:
            assert "data" in state_dict
            self._data.load_state_dict(state_dict["data"])

    def state_dict(self):
        _state_dict = {"token_buffer": self._token_buffer}

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
        else:
            # Save the iterable dataset's state to later efficiently resume from it
            # https://huggingface.co/docs/datasets/v3.5.0/en/stream#save-a-dataset-checkpoint-and-resume-iteration
            _state_dict["data"] = self._data.state_dict()

        return _state_dict


def build_hf_dataloader(
    dp_world_size: int,
    dp_rank: int,
    tokenizer: BaseTokenizer,
    job_config: JobConfig,
    infinite: bool = True,
) -> ParallelAwareDataloader:
    """Build a data loader for HuggingFace datasets."""
    dataset_name = job_config.training.dataset
    dataset_path = job_config.training.dataset_path
    batch_size = job_config.training.local_batch_size
    seq_len = job_config.training.seq_len

    hf_ds = HuggingFaceDataset(
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        seq_len=seq_len,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        infinite=infinite,
    )

    return ParallelAwareDataloader(
        dataset=hf_ds,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        batch_size=batch_size,
    )


def build_hf_validation_dataloader(
    dp_world_size: int,
    dp_rank: int,
    tokenizer: BaseTokenizer,
    job_config: JobConfig,
    infinite: bool = False,
) -> ParallelAwareDataloader:
    """Build a validation data loader for HuggingFace datasets."""
    dataset_name = job_config.validation.dataset
    dataset_path = job_config.validation.dataset_path
    batch_size = job_config.validation.local_batch_size
    seq_len = job_config.validation.seq_len

    hf_ds = HuggingFaceDataset(
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        seq_len=seq_len,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        infinite=infinite,
    )

    return ParallelAwareDataloader(
        dataset=hf_ds,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        batch_size=batch_size,
    )
