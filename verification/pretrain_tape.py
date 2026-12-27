"""Feed the same training and evaluation batches and RNG streams to both pretraining loops."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.train_wav import main
from ura.train.pretrain_wav import GPURingBuffer


def run():
    mode = os.environ["URA_PRETRAIN_TAPE_MODE"]
    assert mode in ("record", "replay")
    directory = Path(os.environ["URA_PRETRAIN_TAPE_DIR"]) / os.getenv("RANK", "0")
    if mode == "record":
        directory.mkdir(parents=True)
    sample = GPURingBuffer.sample_windows
    index = 0

    def draw(buf, batch_size, hist_len=50, horizon=8):
        nonlocal index
        path = directory / f"batch_{index}.pt"
        index += 1
        shape = (batch_size, hist_len, horizon)
        if mode == "record":
            batch = sample(buf, *shape)
            assert batch is not None
            record = dict(batch=batch, shape=shape, gpu=torch.cuda.get_rng_state(), cpu=torch.get_rng_state())
            torch.save(record, path)
            return batch
        record = torch.load(path, map_location="cpu", weights_only=True)
        assert record["shape"] == shape, (path, record["shape"], shape)
        torch.cuda.set_rng_state(record["gpu"])
        torch.set_rng_state(record["cpu"])
        return {name: data.to(buf.device) for name, data in record["batch"].items()}

    with patch.object(GPURingBuffer, "sample_windows", draw):
        main()
    assert index == len(list(directory.glob("batch_*.pt")))
    print(mode, directory.name, index, "windows", flush=True)


if __name__ == "__main__":
    run()
