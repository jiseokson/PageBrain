"""Prepare a deterministic OASST1 prompt pool for PageBrain benchmarks.

This script downloads the English root prompts from OpenAssistant/oasst1,
measures their lengths with the selected tokenizer, and writes a bounded,
deterministically selected JSONL prompt pool plus a metadata sidecar.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata

from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer


DATASET_ID = 'OpenAssistant/oasst1'
SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path('benchmark_data/oasst1-gpt2.jsonl')


@dataclass(frozen=True)
class BucketSpec:
  name: str
  min_tokens: int
  max_tokens: int
  count: int

  def contains(self, token_count: int) -> bool:
    return self.min_tokens <= token_count <= self.max_tokens


@dataclass(frozen=True)
class PromptCandidate:
  message_id: str
  text: str
  token_count: int
  bucket: str
  review_count: Optional[int]


DEFAULT_BUCKETS = (
  BucketSpec('short', 8, 24, 200),
  BucketSpec('medium', 48, 80, 200),
  BucketSpec('long', 224, 288, 100),
  BucketSpec('very_long', 480, 544, 50),
)


def parse_bucket(value: str) -> BucketSpec:
  parts = value.split(':')
  if len(parts) != 4:
    raise argparse.ArgumentTypeError(
      'bucket must have the form NAME:MIN_TOKENS:MAX_TOKENS:COUNT'
    )

  name = parts[0].strip()
  if not name:
    raise argparse.ArgumentTypeError('bucket name must not be empty')

  try:
    min_tokens, max_tokens, count = map(int, parts[1:])
  except ValueError as exc:
    raise argparse.ArgumentTypeError(
      'bucket token bounds and count must be integers'
    ) from exc

  if min_tokens < 1:
    raise argparse.ArgumentTypeError('bucket minimum must be at least 1')
  if max_tokens < min_tokens:
    raise argparse.ArgumentTypeError(
      'bucket maximum must be greater than or equal to its minimum'
    )
  if count < 1:
    raise argparse.ArgumentTypeError('bucket count must be at least 1')

  return BucketSpec(name, min_tokens, max_tokens, count)


def validate_buckets(buckets: Sequence[BucketSpec]) -> None:
  names = [bucket.name for bucket in buckets]
  if len(names) != len(set(names)):
    raise ValueError('bucket names must be unique')

  ordered = sorted(buckets, key=lambda bucket: bucket.min_tokens)
  for previous, current in zip(ordered, ordered[1:]):
    if previous.max_tokens >= current.min_tokens:
      raise ValueError(
        f'buckets overlap: {previous.name} and {current.name}'
      )


def normalize_for_deduplication(text: str) -> str:
  normalized = unicodedata.normalize('NFKC', text)
  return ' '.join(normalized.split()).casefold()


def find_bucket(
  token_count: int,
  buckets: Sequence[BucketSpec],
) -> Optional[BucketSpec]:
  for bucket in buckets:
    if bucket.contains(token_count):
      return bucket
  return None


def row_rejection_reason(
  row: Dict[str, Any],
  language: str,
  require_reviewed: bool,
) -> Optional[str]:
  if row.get('role') != 'prompter':
    return 'not_prompter'
  if row.get('parent_id') not in (None, ''):
    return 'not_root'
  if row.get('lang') != language:
    return 'wrong_language'
  if bool(row.get('deleted', False)):
    return 'deleted'
  if require_reviewed and row.get('review_result') is not True:
    return 'not_reviewed'

  text = row.get('text')
  if not isinstance(text, str) or not text.strip():
    return 'empty_text'
  if not row.get('message_id'):
    return 'missing_message_id'
  return None


def stable_selection_key(seed: int, message_id: str) -> str:
  value = f'{seed}:{message_id}'.encode('utf-8')
  return hashlib.sha256(value).hexdigest()


def select_candidates(
  candidates: Dict[str, List[PromptCandidate]],
  buckets: Sequence[BucketSpec],
  seed: int,
) -> Tuple[List[PromptCandidate], Dict[str, Dict[str, int]]]:
  selected: List[PromptCandidate] = []
  bucket_counts: Dict[str, Dict[str, int]] = {}

  for bucket in buckets:
    available = sorted(
      candidates[bucket.name],
      key=lambda candidate: stable_selection_key(seed, candidate.message_id),
    )
    chosen = available[:bucket.count]
    selected.extend(chosen)
    bucket_counts[bucket.name] = {
      'requested': bucket.count,
      'available': len(available),
      'selected': len(chosen),
    }

  return selected, bucket_counts


def resolve_dataset_revision(revision: str) -> str:
  info = HfApi().dataset_info(DATASET_ID, revision=revision)
  if not info.sha:
    raise RuntimeError(f'could not resolve {DATASET_ID}@{revision}')
  return info.sha


def resolve_tokenizer_revision(
  tokenizer_name: str,
  revision: str,
) -> Tuple[str, Optional[str]]:
  local_path = Path(tokenizer_name).expanduser()
  if local_path.exists():
    return str(local_path.resolve()), None

  info = HfApi().model_info(tokenizer_name, revision=revision)
  if not info.sha:
    raise RuntimeError(f'could not resolve {tokenizer_name}@{revision}')
  return tokenizer_name, info.sha


def iter_candidates(
  rows: Iterable[Dict[str, Any]],
  tokenizer,
  buckets: Sequence[BucketSpec],
  language: str,
  require_reviewed: bool,
  quiet: bool,
) -> Tuple[Dict[str, List[PromptCandidate]], Counter]:
  candidates = {bucket.name: [] for bucket in buckets}
  stats: Counter = Counter()
  seen_text_hashes = set()

  for row in rows:
    stats['scanned'] += 1
    if not quiet and stats['scanned'] % 5000 == 0:
      print(
        f'Scanned {stats["scanned"]:,} rows; '
        f'accepted {sum(len(items) for items in candidates.values()):,}'
      )

    reason = row_rejection_reason(row, language, require_reviewed)
    if reason is not None:
      stats[f'rejected_{reason}'] += 1
      continue

    text = row['text'].replace('\x00', '').strip()
    normalized = normalize_for_deduplication(text)
    if not normalized:
      stats['rejected_empty_after_normalization'] += 1
      continue

    text_hash = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    if text_hash in seen_text_hashes:
      stats['rejected_duplicate'] += 1
      continue

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    token_count = len(token_ids)
    bucket = find_bucket(token_count, buckets)
    if bucket is None:
      stats['rejected_outside_buckets'] += 1
      continue

    seen_text_hashes.add(text_hash)
    review_count = row.get('review_count')
    candidate = PromptCandidate(
      message_id=str(row['message_id']),
      text=text,
      token_count=token_count,
      bucket=bucket.name,
      review_count=int(review_count) if review_count is not None else None,
    )
    candidates[bucket.name].append(candidate)
    stats[f'candidate_{bucket.name}'] += 1

  return candidates, stats


def output_rows(
  selected: Sequence[PromptCandidate],
  source_revision: str,
  tokenizer_name: str,
  tokenizer_revision: Optional[str],
  split: str,
  language: str,
) -> List[Dict[str, Any]]:
  rows = []
  for candidate in selected:
    rows.append(
      {
        'schema_version': SCHEMA_VERSION,
        'prompt_id': f'oasst1:{candidate.message_id}',
        'text': candidate.text,
        'language': language,
        'token_count': candidate.token_count,
        'bucket': candidate.bucket,
        'review_count': candidate.review_count,
        'source': DATASET_ID,
        'source_split': split,
        'source_revision': source_revision,
        'tokenizer': tokenizer_name,
        'tokenizer_revision': tokenizer_revision,
      }
    )
  return rows


def write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary_path: Optional[Path] = None
  digest = hashlib.sha256()

  try:
    with tempfile.NamedTemporaryFile(
      mode='wb',
      dir=path.parent,
      prefix=f'.{path.name}.',
      suffix='.tmp',
      delete=False,
    ) as output_file:
      temporary_path = Path(output_file.name)
      for row in rows:
        encoded = (
          json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
        ).encode('utf-8')
        output_file.write(encoded)
        digest.update(encoded)
      output_file.flush()
      os.fsync(output_file.fileno())
    os.replace(temporary_path, path)
  finally:
    if temporary_path is not None and temporary_path.exists():
      temporary_path.unlink()

  return digest.hexdigest()


def write_json_atomic(path: Path, value: Dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary_path: Optional[Path] = None

  try:
    with tempfile.NamedTemporaryFile(
      mode='w',
      encoding='utf-8',
      dir=path.parent,
      prefix=f'.{path.name}.',
      suffix='.tmp',
      delete=False,
    ) as output_file:
      temporary_path = Path(output_file.name)
      json.dump(value, output_file, ensure_ascii=False, indent=2, sort_keys=True)
      output_file.write('\n')
      output_file.flush()
      os.fsync(output_file.fileno())
    os.replace(temporary_path, path)
  finally:
    if temporary_path is not None and temporary_path.exists():
      temporary_path.unlink()


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description=(
      'Download reviewed English root prompts from OpenAssistant/oasst1 '
      'and prepare a deterministic, tokenizer-bucketed JSONL prompt pool.'
    ),
  )
  parser.add_argument(
    '--output',
    type=Path,
    default=DEFAULT_OUTPUT,
    help=f'output JSONL path (default: {DEFAULT_OUTPUT})',
  )
  parser.add_argument(
    '--revision',
    default='main',
    help='OASST1 branch, tag, or commit to resolve and download',
  )
  parser.add_argument('--split', default='train', help='dataset split to use')
  parser.add_argument(
    '--tokenizer',
    default='openai-community/gpt2',
    help='Hugging Face tokenizer name or local path',
  )
  parser.add_argument(
    '--tokenizer-revision',
    default='main',
    help='tokenizer branch, tag, or commit to resolve',
  )
  parser.add_argument('--language', default='en', help='OASST1 language code')
  parser.add_argument('--seed', type=int, default=42, help='selection seed')
  parser.add_argument(
    '--bucket',
    action='append',
    type=parse_bucket,
    metavar='NAME:MIN:MAX:COUNT',
    help=(
      'token bucket; repeat to define multiple buckets. Defaults: '
      + ', '.join(
        f'{bucket.name}:{bucket.min_tokens}:{bucket.max_tokens}:{bucket.count}'
        for bucket in DEFAULT_BUCKETS
      )
    ),
  )
  parser.add_argument(
    '--require-reviewed',
    action=argparse.BooleanOptionalAction,
    default=True,
    help='require review_result=true (default: true)',
  )
  parser.add_argument(
    '--streaming',
    action=argparse.BooleanOptionalAction,
    default=True,
    help='stream the dataset instead of materializing it (default: true)',
  )
  parser.add_argument('--cache-dir', type=Path, help='Hugging Face cache path')
  parser.add_argument(
    '--require-full-buckets',
    action='store_true',
    help='fail if any bucket contains fewer prompts than requested',
  )
  parser.add_argument(
    '--overwrite',
    action='store_true',
    help='replace an existing output and metadata file',
  )
  parser.add_argument('--quiet', action='store_true', help='suppress progress output')
  return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
  args = build_parser().parse_args(argv)
  buckets = tuple(args.bucket or DEFAULT_BUCKETS)

  try:
    validate_buckets(buckets)
  except ValueError as exc:
    raise SystemExit(f'Invalid bucket configuration: {exc}') from exc

  output_path = args.output.expanduser().resolve()
  metadata_path = output_path.with_suffix('.metadata.json')
  existing = [path for path in (output_path, metadata_path) if path.exists()]
  if existing and not args.overwrite:
    paths = ', '.join(str(path) for path in existing)
    raise SystemExit(f'Output already exists: {paths}. Use --overwrite to replace it.')

  if not args.quiet:
    print(f'Resolving {DATASET_ID}@{args.revision}...')
  source_revision = resolve_dataset_revision(args.revision)

  if not args.quiet:
    print(f'Resolving tokenizer {args.tokenizer}@{args.tokenizer_revision}...')
  tokenizer_location, tokenizer_revision = resolve_tokenizer_revision(
    args.tokenizer,
    args.tokenizer_revision,
  )

  tokenizer = AutoTokenizer.from_pretrained(
    tokenizer_location,
    revision=tokenizer_revision,
  )

  if not args.quiet:
    print(
      f'Loading {DATASET_ID}@{source_revision} '
      f'(split={args.split}, streaming={args.streaming})...'
    )
  dataset = load_dataset(
    DATASET_ID,
    split=args.split,
    revision=source_revision,
    streaming=args.streaming,
    cache_dir=str(args.cache_dir.expanduser()) if args.cache_dir else None,
  )

  candidates, stats = iter_candidates(
    dataset,
    tokenizer,
    buckets,
    args.language,
    args.require_reviewed,
    args.quiet,
  )
  selected, bucket_counts = select_candidates(candidates, buckets, args.seed)

  shortages = {
    name: counts
    for name, counts in bucket_counts.items()
    if counts['selected'] < counts['requested']
  }
  if shortages and args.require_full_buckets:
    details = ', '.join(
      f'{name}={counts["available"]}/{counts["requested"]}'
      for name, counts in shortages.items()
    )
    raise SystemExit(f'Not enough prompts to fill all buckets: {details}')
  if not selected:
    raise SystemExit('No prompts matched the requested filters and buckets.')

  rows = output_rows(
    selected,
    source_revision,
    args.tokenizer,
    tokenizer_revision,
    args.split,
    args.language,
  )
  output_sha256 = write_jsonl_atomic(output_path, rows)

  metadata = {
    'schema_version': SCHEMA_VERSION,
    'created_at': datetime.now(timezone.utc).isoformat(),
    'source': {
      'dataset': DATASET_ID,
      'url': f'https://huggingface.co/datasets/{DATASET_ID}',
      'license': 'apache-2.0',
      'requested_revision': args.revision,
      'resolved_revision': source_revision,
      'split': args.split,
      'language': args.language,
      'require_reviewed': args.require_reviewed,
      'filters': {
        'role': 'prompter',
        'root_only': True,
        'exclude_deleted': True,
      },
    },
    'tokenizer': {
      'name': args.tokenizer,
      'requested_revision': args.tokenizer_revision,
      'resolved_revision': tokenizer_revision,
      'model_max_length': tokenizer.model_max_length,
    },
    'selection': {
      'seed': args.seed,
      'algorithm': 'sha256(seed:message_id)',
      'buckets': [asdict(bucket) for bucket in buckets],
      'bucket_counts': bucket_counts,
    },
    'processing_stats': dict(sorted(stats.items())),
    'output': {
      'path': str(output_path),
      'rows': len(rows),
      'sha256': output_sha256,
    },
  }
  write_json_atomic(metadata_path, metadata)

  if not args.quiet:
    print('\nPrepared OASST1 prompt pool:')
    for bucket in buckets:
      counts = bucket_counts[bucket.name]
      suffix = ' (shortfall)' if counts['selected'] < counts['requested'] else ''
      print(
        f'  {bucket.name:<10} '
        f'{counts["selected"]:>4}/{counts["requested"]:<4} selected '
        f'from {counts["available"]:>4} candidates{suffix}'
      )
    print(f'  total      {len(rows):>4} prompts')
    print(f'  output     {output_path}')
    print(f'  metadata   {metadata_path}')
    print(f'  sha256     {output_sha256}')

  return 0


if __name__ == '__main__':
  raise SystemExit(main())
