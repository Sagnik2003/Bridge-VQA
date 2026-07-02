import os
import queue
import threading
import safetensors.torch
from transformers import Trainer
from transformers.trainer import SAFE_WEIGHTS_NAME, logger


class ThreadedIterator:
    """
    Background thread batch prefetcher for PyTorch DataLoader.
    Designed specifically for Windows environments to avoid multiprocessing issues in Jupyter/Scripts.
    """
    def __init__(self, dataloader, prefetch_factor: int = 2):
        self.dataloader = dataloader
        self.queue = queue.Queue(maxsize=prefetch_factor)
        self.stop_event = threading.Event()
        self.dataloader_iter = iter(dataloader)

        # Start prefetch thread
        self.thread = threading.Thread(target=self._prefetch, daemon=True)
        self.thread.start()

    def _prefetch(self):
        try:
            while not self.stop_event.is_set():
                try:
                    batch = next(self.dataloader_iter)
                except StopIteration:
                    self.queue.put(None)
                    break
                except Exception as e:
                    self.queue.put(e)
                    break
                self.queue.put(batch)
        except Exception as e:
            try:
                self.queue.put(e)
            except Exception:
                pass

    def __next__(self):
        batch = self.queue.get()
        if batch is None:
            raise StopIteration
        if isinstance(batch, Exception):
            raise batch
        return batch

    def __del__(self):
        self.stop_event.set()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break


class ThreadedDataLoader:
    """
    Wrapper for DataLoader that uses ThreadedIterator for asynchronous batch prefetching.
    """
    def __init__(self, dataloader, prefetch_factor: int = 2):
        self.dataloader = dataloader
        self.prefetch_factor = prefetch_factor

    def __len__(self):
        return len(self.dataloader)

    @property
    def dataset(self):
        return self.dataloader.dataset

    def __iter__(self):
        return ThreadedIterator(self.dataloader, self.prefetch_factor)


class ThreadedTrainer(Trainer):
    """
    Custom Hugging Face Trainer subclass that:
    1. Wraps DataLoaders with ThreadedDataLoader to prevent OS-specific multiprocessing worker deadlocks.
    2. Overrides _save to only persist trainable parameters (LoRA + Bridge layers), saving GBs of disk space
       and bypassing safetensors non-contiguous tensor issues.
    """
    def get_train_dataloader(self):
        dataloader = super().get_train_dataloader()
        return ThreadedDataLoader(dataloader)

    def get_eval_dataloader(self, eval_dataset=None):
        dataloader = super().get_eval_dataloader(eval_dataset)
        return ThreadedDataLoader(dataloader)

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        if state_dict is None:
            full_state_dict = self.model.state_dict()
            trainable_names = {
                name for name, param in self.model.named_parameters() if param.requires_grad
            }
            state_dict = {k: v for k, v in full_state_dict.items() if k in trainable_names}

        # Ensure contiguous memory layout for safetensors compatibility
        state_dict = {
            k: v.contiguous() if not v.is_contiguous() else v
            for k, v in state_dict.items()
        }

        logger.info(
            f"Saving trainable parameters ({len(state_dict)} tensors) state dict to {output_dir}"
        )
        safetensors.torch.save_file(
            state_dict, os.path.join(output_dir, SAFE_WEIGHTS_NAME), metadata={"format": "pt"}
        )
