#!/usr/bin/env python3
"""Generate a multi-granular label (MGL) embedding bundle for SOAR.

Supports single template or remote-sensing multi-template prompt ensembling,
and all Table 5 aggregations: weighted, avg, max, original.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from soar.text_embeddings import (aggregate_mgl_vectors,  # noqa: E402
                                  deterministic_debug_embeddings,
                                  load_label_spec, save_embedding_bundle)

RS_TEMPLATES = (
    'a satellite image of {}',
    'an aerial photograph of {}',
    'a remote sensing image of {}',
    'an overhead view of {}',
    'a top-down satellite view of {}',
    '{}',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=Path,
                        default=PROJECT / 'resources/multigranular_labels.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--aggregation', default='weighted',
                        choices=('weighted', 'avg', 'max', 'original'))
    parser.add_argument('--ori-weight', type=float, default=0.5)
    parser.add_argument('--remoteclip-checkpoint', type=Path)
    parser.add_argument('--model-name', default='ViT-L-14')
    parser.add_argument('--template', default='a satellite image of {}')
    parser.add_argument('--multi-template', action='store_true',
                        help='Average text embeddings over 6 remote-sensing templates.')
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def remoteclip_embeddings(args: argparse.Namespace,
                          labels: list[dict]) -> torch.Tensor:
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(args.model_name)
    checkpoint = torch.load(args.remoteclip_checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model_name)
    templates = RS_TEMPLATES if args.multi_template else (args.template,)
    rows = []
    with torch.no_grad():
        for label in labels:
            phrases = [label['name'], label['superordinate'], *label['alternatives']]
            phrase_vecs = []
            for phrase in phrases:
                clean_phrase = phrase.replace('-', ' ')
                prompts = [tpl.format(clean_phrase) for tpl in templates]
                tokens = tokenizer(prompts)
                encoded = F.normalize(model.encode_text(tokens).float(), dim=-1)
                phrase_vecs.append(F.normalize(encoded.mean(0), dim=0))
            rows.append(aggregate_mgl_vectors(
                torch.stack(phrase_vecs), args.aggregation, args.ori_weight))
    return torch.stack(rows)


def main() -> None:
    args = parse_args()
    labels = load_label_spec(args.labels)
    debug = args.remoteclip_checkpoint is None
    templates_used = list(RS_TEMPLATES) if args.multi_template else [args.template]
    if debug:
        embeddings = deterministic_debug_embeddings(
            labels, args.embedding_dim, args.seed,
            args.aggregation, args.ori_weight)
        checkpoint_hash = None
        model_name = 'deterministic-debug'
    else:
        embeddings = remoteclip_embeddings(args, labels)
        checkpoint_hash = sha256(args.remoteclip_checkpoint)
        model_name = args.model_name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_embedding_bundle(
        args.output, embeddings, [item['name'] for item in labels],
        debug=debug, seed=args.seed, model_name=model_name,
        checkpoint_hash=checkpoint_hash, templates=templates_used,
        aggregation=args.aggregation, ori_weight=args.ori_weight)
    print(f'wrote {embeddings.shape} to {args.output} '
          f'(debug={debug}, agg={args.aggregation}, multi_tpl={args.multi_template})')


if __name__ == '__main__':
    main()
