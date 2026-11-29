"""
dataset.py - Dataset, collate_fn y sampler del lipreader.

Vive en un .py (y no en el notebook) para que los workers del DataLoader puedan
importarlo en Windows, donde multiprocessing usa "spawn".

Diferencias con la versión del notebook:
  * `char_to_idx` entra por el constructor: los workers no ven las globales del notebook.
  * Los frames salen en uint8 (T, 3, H, W). La conversión a float y la división por 255
    se hacen en la GPU: 4x menos memoria y menos transferencia.
        videos = batch["videos"].to(DEVICE, non_blocking=True).float().div_(255)
  * Augmentation opcional (solo con train=True): random crop + resize y flip horizontal.
  * make_loader() arma el DataLoader con workers, pin_memory y prefetch.
"""
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

# OpenCV con varios hilos por worker sobresuscribe la CPU.
cv2.setNumThreads(0)


class ViSpeRDataset(Dataset):
    def __init__(self, dataframe, char_to_idx, train=False, crop_frac=0.92):
        """
        dataframe : DataFrame con columnas "path" y "label".
        char_to_idx : dict carácter -> índice (el mismo que usa el modelo).
        train : activa la augmentation (usarlo solo en el dataset de entrenamiento).
        crop_frac : fracción del lado que se conserva en el random crop (0.92 -> 88 de 96 px).
        """
        df = dataframe.reset_index(drop=True)
        # Listas simples en vez del DataFrame: más livianas de enviar a cada worker.
        self.paths = df["path"].astype(str).tolist()
        self.labels = df["label"].astype(str).tolist()
        self.char_to_idx = char_to_idx
        self.train = train
        self.crop_frac = crop_frac

    def __len__(self):
        return len(self.paths)

    def _augment(self, video):
        """video: uint8 (T, 3, H, W). Mismo crop y mismo flip para todo el clip."""
        _, _, h, w = video.shape
        ch, cw = int(h * self.crop_frac), int(w * self.crop_frac)
        y = random.randint(0, h - ch)
        x = random.randint(0, w - cw)
        video = video[:, :, y:y + ch, x:x + cw]
        video = F.interpolate(video.float(), size=(h, w), mode="bilinear", align_corners=False)
        video = video.round().clamp_(0, 255).to(torch.uint8)
        if random.random() < 0.5:
            video = video.flip(-1)
        return video

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir: {path}")

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames:
            raise RuntimeError(f"El clip no contiene frames: {path}")

        # uint8 (T, H, W, 3) -> (T, 3, H, W). Sin pasar a float acá.
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)

        if self.train:
            video = self._augment(video)

        target = torch.tensor([self.char_to_idx[c] for c in label], dtype=torch.long)

        return {
            "video": video,
            "target": target,
            "input_length": video.shape[0],
            "target_length": target.numel(),
            "text": label,
            "path": path,
        }


def collate_fn(batch):
    videos = [item["video"] for item in batch]
    targets = [item["target"] for item in batch]

    input_lengths = torch.tensor([v.shape[0] for v in videos], dtype=torch.long)
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)

    max_frames = input_lengths.max().item()

    # Mismo dtype que los videos (uint8 acá): el padding queda en 0 = negro, como antes.
    padded_videos = torch.zeros(
        len(batch), max_frames, *videos[0].shape[1:], dtype=videos[0].dtype
    )
    for i, video in enumerate(videos):
        padded_videos[i, : video.shape[0]] = video

    return {
        "videos": padded_videos,
        "targets": torch.cat(targets),
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "texts": [item["text"] for item in batch],
        "paths": [item["path"] for item in batch],
    }


class BucketBatchSampler(Sampler):
    """Agrupa clips de longitud parecida: menos padding y estadísticas de BatchNorm más estables."""

    def __init__(self, lengths, batch_size, shuffle=True, pool_mult=50, seed=0):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool = batch_size * pool_mult
        self.rng = random.Random(seed)

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            self.rng.shuffle(idx)
        batches = []
        for s in range(0, len(idx), self.pool):
            chunk = sorted(idx[s:s + self.pool], key=lambda i: self.lengths[i])
            batches += [chunk[b:b + self.batch_size] for b in range(0, len(chunk), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


def make_loader(dataset, lengths, batch_size, shuffle, num_workers=6, seed=0,
                persistent_workers=True, prefetch_factor=4):
    """
    DataLoader con el sampler por longitud, workers, pin_memory y prefetch.

    lengths : df["frames"] del mismo DataFrame con el que armaste el dataset.
    Si num_workers == 0 se ignoran persistent_workers y prefetch_factor
    (PyTorch los rechaza sin workers).
    """
    kwargs = dict(
        batch_sampler=BucketBatchSampler(lengths, batch_size, shuffle=shuffle, seed=seed),
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = persistent_workers
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kwargs)