"""Chunked reading of interaction data from disk: single files or sharded folders."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rankfm_torch.data.protocol import InteractionBatch

FileFormat = Literal["parquet", "csv"]


def discover_shards(path: Path, format: FileFormat) -> list[Path]:
    """Sorted list of shard files for `path` (a single file or a directory of shards).

    Shared by `ChunkedFileSource` and `rankfm_torch.splitting`'s streaming
    split functions so both use identical, deterministic shard discovery.
    """
    path = Path(path)
    suffix = "*.parquet" if format == "parquet" else "*.csv"
    if path.is_dir():
        shards = sorted(path.glob(suffix))
        if not shards:
            raise FileNotFoundError(f"no {suffix} files found in directory {path}")
        return shards
    return [path]


@dataclass
class ChunkedFileSource:
    """Reads interaction data in chunks from a single file or a folder of shards.

    :param path: path to a single file, or a directory containing multiple
        ``.parquet``/``.csv`` shard files (discovered via sorted glob, giving a
        deterministic iteration order regardless of shard count/boundaries).
    :param format: 'parquet' or 'csv'.
    :param user_col: name of the user-id column.
    :param item_col: name of the item-id column.
    :param sample_weight_col: optional name of a sample-weight column.
    :param chunk_size: default rows per chunk yielded from `iter_chunks`.
    """

    path: Path
    format: FileFormat
    user_col: str
    item_col: str
    sample_weight_col: str | None = None
    chunk_size: int = 1_000_000
    _cached_len: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def _shard_paths(self) -> list[Path]:
        return discover_shards(self.path, self.format)

    def _columns(self) -> list[str]:
        cols = [self.user_col, self.item_col]
        if self.sample_weight_col is not None:
            cols.append(self.sample_weight_col)
        return cols

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[InteractionBatch]:
        size = chunk_size or self.chunk_size
        columns = self._columns()
        for shard in self._shard_paths():
            if self.format == "parquet":
                yield from self._iter_parquet_shard(shard, columns, size)
            else:
                yield from self._iter_csv_shard(shard, columns, size)

    def _iter_parquet_shard(
        self, shard: Path, columns: list[str], size: int
    ) -> Iterator[InteractionBatch]:
        parquet_file = pq.ParquetFile(shard)
        for batch in parquet_file.iter_batches(batch_size=size, columns=columns):
            yield self._batch_from_frame(batch.to_pandas())

    def _iter_csv_shard(
        self, shard: Path, columns: list[str], size: int
    ) -> Iterator[InteractionBatch]:
        for chunk in pd.read_csv(shard, usecols=columns, chunksize=size):
            yield self._batch_from_frame(chunk)

    def _batch_from_frame(self, df: pd.DataFrame) -> InteractionBatch:
        sw = None
        if self.sample_weight_col is not None:
            sw = df[self.sample_weight_col].to_numpy(dtype=np.float32)
        return InteractionBatch(
            user_id=df[self.user_col].to_numpy(),
            item_id=df[self.item_col].to_numpy(),
            sample_weight=sw,
        )

    def __len__(self) -> int:
        if self._cached_len is not None:
            return self._cached_len
        total = 0
        if self.format == "parquet":
            for shard in self._shard_paths():
                metadata = pq.ParquetFile(shard).metadata
                total += metadata.num_rows
        else:
            for shard in self._shard_paths():
                for chunk in pd.read_csv(shard, usecols=[self.user_col], chunksize=self.chunk_size):
                    total += len(chunk)
        self._cached_len = total
        return total
