"""Multi-granular label embeddings and open-vocabulary cosine classification."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def load_label_spec(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    labels = payload['labels'] if isinstance(payload, dict) else payload
    required = {'name', 'superordinate', 'alternatives'}
    if not labels or any(not required.issubset(item) for item in labels):
        raise ValueError(f'invalid multi-granular label specification: {path}')
    names = [item['name'] for item in labels]
    if len(set(names)) != len(names):
        raise ValueError('label names must be unique')
    return labels


def aggregate_mgl_vectors(vectors: Tensor, aggregation: str = 'weighted',
                          ori_weight: float = 0.5) -> Tensor:
    """Aggregate [original, *extended] normalized vectors (Table 5 of SOAR)."""
    if vectors.ndim != 2 or vectors.shape[0] < 1:
        raise ValueError('vectors must have shape [num_phrases, dim]')
    vectors = F.normalize(vectors.float(), dim=-1)
    if vectors.shape[0] == 1 or aggregation == 'original':
        return vectors[0]
    if aggregation == 'weighted':
        original = vectors[0]
        extended = vectors[1:].mean(0)
        return F.normalize(ori_weight * original + (1.0 - ori_weight) * extended,
                           dim=0)
    if aggregation == 'avg':
        return F.normalize(vectors.mean(0), dim=0)
    if aggregation == 'max':
        return F.normalize(vectors.amax(0), dim=0)
    raise ValueError(
        f'unsupported aggregation {aggregation!r}; expected '
        "'weighted', 'avg', 'max', or 'original'")


def deterministic_debug_embeddings(labels: Sequence[dict[str, Any]],
                                   embedding_dim: int = 1024,
                                   seed: int = 0,
                                   aggregation: str = 'weighted',
                                   ori_weight: float = 0.5) -> Tensor:
    """Create stable smoke-only embeddings, independent of Python hash state."""
    rows = []
    for label in labels:
        phrases = [label['name'], label['superordinate'], *label['alternatives']]
        vectors = []
        for phrase in phrases:
            digest = hashlib.sha256(f'{seed}:{phrase}'.encode()).digest()
            phrase_seed = int.from_bytes(digest[:8], 'little') % (2**63 - 1)
            generator = torch.Generator().manual_seed(phrase_seed)
            vectors.append(torch.randn(embedding_dim, generator=generator))
        stacked = torch.stack(vectors)
        rows.append(aggregate_mgl_vectors(stacked, aggregation, ori_weight))
    return torch.stack(rows)


def save_embedding_bundle(path: str | Path, embeddings: Tensor,
                          class_names: Sequence[str], **metadata: Any) -> None:
    payload = dict(embeddings=embeddings.detach().cpu(),
                   class_names=list(class_names), metadata=metadata)
    torch.save(payload, path)


def load_embedding_bundle(path: str | Path,
                          expected_names: Sequence[str] | None = None
                          ) -> tuple[Tensor, dict[str, Any]]:
    payload = torch.load(path, map_location='cpu')
    names = payload.get('class_names')
    if expected_names is not None and list(expected_names) != names:
        raise ValueError(
            f'class order mismatch: expected {list(expected_names)}, got {names}')
    embedding = payload['embeddings'].float()
    if embedding.ndim != 2 or embedding.shape[0] != len(names):
        raise ValueError('embedding bundle shape does not match class_names')
    return F.normalize(embedding, dim=-1), payload.get('metadata', {})


class MGLProjection(nn.Module):
    """Project visual queries and classify with normalized MGL text embeddings."""

    def __init__(self, visual_dims: int, embeddings: Tensor,
                 learnable_logit_scale: bool = True,
                 initial_temperature: float = .07,
                 use_bias: bool = True,
                 prior_prob: float = 0.01) -> None:
        super().__init__()
        if embeddings.ndim != 2:
            raise ValueError('embeddings must have shape [classes, dimensions]')
        self.visual_dims = visual_dims
        self.text_dims = embeddings.shape[1]
        self.visual_projection = nn.Linear(visual_dims, self.text_dims)
        self.register_buffer(
            'text_embeddings', F.normalize(embeddings.float(), dim=-1),
            persistent=True)
        value = torch.tensor(initial_temperature, dtype=torch.float32).log().neg()
        self.logit_scale = nn.Parameter(value, requires_grad=learnable_logit_scale)
        if use_bias:
            prior_bias = -math.log((1.0 - prior_prob) / prior_prob)
            self.bias = nn.Parameter(torch.full((1,), prior_bias))
        else:
            self.register_parameter('bias', None)

    @property
    def out_features(self) -> int:
        return int(self.text_embeddings.shape[0])

    @torch.no_grad()
    def set_text_embeddings(self, embeddings: Tensor) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.text_dims:
            raise ValueError(
                f'expected embeddings [C, {self.text_dims}], got {tuple(embeddings.shape)}')
        normalized = F.normalize(
            embeddings.to(device=self.text_embeddings.device,
                          dtype=self.text_embeddings.dtype), dim=-1)
        self.text_embeddings = normalized

    def forward(self, visual: Tensor,
                text_embeddings: Tensor | None = None) -> Tensor:
        visual = F.normalize(self.visual_projection(visual).float(), dim=-1)
        if text_embeddings is None:
            text = self.text_embeddings.to(dtype=torch.float32, device=visual.device)
        else:
            text = F.normalize(
                text_embeddings.to(dtype=torch.float32, device=visual.device), dim=-1)
        scale = self.logit_scale.float().exp().clamp(max=100)
        logits = scale * (visual @ text.t())
        if self.bias is not None:
            logits = logits + self.bias.float()
        return logits
