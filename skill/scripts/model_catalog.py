"""Shared download manifest. Sizes are bytes, not decimal GB or GiB."""
from __future__ import annotations

import json
import os
from pathlib import Path

_DATA = json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
CHAT = _DATA['chat']


def chat_route_id(preset: dict) -> str:
    prefix = preset['Alias'] + '-'
    return preset['ID'] if preset['ID'].startswith(prefix) else prefix + preset['ID']


def chat_preset(filename: str, repo: str = '') -> dict | None:
    return next((p for p in CHAT if p['FileName'] == filename and (not repo or repo == p['HFRepo'])), None)


SIZES = _DATA['sizes']
H3 = _DATA['h3']
PRESETS = _DATA['presets']
H3_PACKS = ('h3_image', 'h3_video', 'h3_ref')


def precision(raw: str) -> str:
    raw = raw.strip().lower() or 'quality'
    value = PRESETS.get(raw, raw)
    parts = value.split(':')
    if len(parts) != 4 or any(q not in H3[k] for k, q in zip(('image', 'video', 'encoder', 'video_vae'), parts, strict=True)):
        raise ValueError('COMFYUI_H3_PRECISION: expected max/quality/balanced/compact or image:video:encoder:video_vae')
    return value


PRECISION = precision(os.environ.get('COMFYUI_H3_PRECISION', 'quality'))


def h3_assets(pack: str, profile: str = PRECISION) -> dict:
    image, video, encoder, vae = precision(profile).split(':')
    parts = {'encoder': H3['encoder'][encoder]}
    if pack == 'h3_image':
        parts.update(backbone=H3['image'][image], image_vae=H3['image_vae']['fp16'])
    elif pack in ('h3_video', 'h3_ref'):
        parts.update(backbone=H3[pack[3:]][video], video_vae=H3['video_vae'][vae], audio_vae=H3['audio_vae']['fp32'])
    else:
        raise ValueError(f'Unknown H3 pack: {pack}')
    return parts


def _spec(a: dict) -> tuple[str, str, str, int]:
    return a['repo'], a['path'], a['target'], a['bytes']


def pack_specs(profile: str = PRECISION) -> dict:
    packs = {k: tuple(map(_spec, assets)) for k, assets in _DATA['packs'].items()}
    for name in H3_PACKS:
        packs[name] = tuple(map(_spec, h3_assets(name, profile).values()))
    return packs


# Old variants must remain reclaimable after switching precision on hot restart.
H3_ALL_FILES = tuple(_spec(a) for group in H3.values() for a in group.values())
