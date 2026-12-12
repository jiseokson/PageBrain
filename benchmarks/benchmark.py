"""End-to-end serving benchmark for the PageBrain SSE endpoint."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Sequence, Tuple

import aiohttp


DEFAULT_URL = 'http://127.0.0.1:8000/generate'
DEFAULT_WORKLOAD = Path('benchmark_data/oasst1-gpt2.jsonl')
DEFAULT_OUTPUT_DIR = Path('benchmark_results')


@dataclass(frozen=True)
class Preset:
  concurrency: Tuple[int, ...]
  num_requests: int
  warmup_requests: int
  repeats: int
  cooldown_seconds: float


PRESETS = {
  'smoke': Preset((1, 8), 20, 4, 1, 0.0),
  'standard': Preset((1, 8, 32, 64), 200, 20, 3, 2.0),
  'rigorous': Preset((1, 2, 4, 8, 16, 32, 64), 500, 20, 5, 3.0),
}


@dataclass(frozen=True)
class Scenario:
  name: str
  bucket_outputs: Tuple[Tuple[str, int], ...]
  bucket_weights: Tuple[float, ...] = ()

  def output_for(self, bucket: str) -> int:
    return dict(self.bucket_outputs)[bucket]


SCENARIOS = {
  'short': Scenario('short', (('short', 32),)),
  'balanced': Scenario('balanced', (('medium', 64),)),
  'prefill-heavy': Scenario('prefill-heavy', (('long', 32),)),
  'decode-heavy': Scenario('decode-heavy', (('short', 128),)),
  'long-context': Scenario('long-context', (('very_long', 64),)),
  'mixed': Scenario(
    'mixed',
    (
      ('short', 32),
      ('medium', 64),
      ('long', 32),
      ('very_long', 64),
    ),
    (0.5, 0.3, 0.1, 0.1),
  ),
}
ALL_SCENARIOS = tuple(SCENARIOS)
DEFAULT_SCENARIOS = ('short', 'balanced')


@dataclass(frozen=True)
class PromptRecord:
  prompt_id: str
  text: str
  bucket: str
  token_count: int


@dataclass(frozen=True)
class RequestSpec:
  spec_id: str
  scenario: str
  trial: int
  request_index: int
  prompt_id: str
  prompt: str
  bucket: str
  input_tokens: int
  max_new_tokens: int
  method: str
  temperature: float
  top_p: float
  top_k: int

  def payload(self) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
      'prompt': self.prompt,
      'max_new_tokens': self.max_new_tokens,
      'method': self.method,
    }
    if self.method != 'greedy':
      payload['temperature'] = self.temperature
    if self.method == 'top_p':
      payload['top_p'] = self.top_p
    elif self.method == 'top_k':
      payload['top_k'] = self.top_k
    return payload


@dataclass
class RequestResult:
  run_name: str
  scenario: str
  trial: int
  concurrency: int
  request_index: int
  spec_id: str
  prompt_id: str
  bucket: str
  input_tokens: int
  requested_output_tokens: int
  received_output_tokens: int = 0
  method: str = 'greedy'
  http_status: Optional[int] = None
  success: bool = False
  error_type: Optional[str] = None
  error_message: Optional[str] = None
  server_request_id: Optional[str] = None
  request_start_offset_ms: Optional[float] = None
  completion_offset_ms: Optional[float] = None
  start_event_ms: Optional[float] = None
  ttft_ms: Optional[float] = None
  e2e_latency_ms: Optional[float] = None
  tpot_ms: Optional[float] = None
  itl_mean_ms: Optional[float] = None
  itl_p95_ms: Optional[float] = None
  generated_text: Optional[str] = None


@dataclass
class SSEState:
  save_response: bool
  start_count: int = 0
  end_count: int = 0
  done_count: int = 0
  phase: str = 'initial'
  request_ids: set = field(default_factory=set)
  start_time: Optional[float] = None
  token_times: List[float] = field(default_factory=list)
  token_texts: List[str] = field(default_factory=list)

  def process(self, data: str, received_at: float) -> None:
    if data == '[DONE]':
      if self.phase != 'ended':
        raise ValueError('[DONE] received before the end event')
      self.done_count += 1
      self.phase = 'done'
      return

    try:
      event = json.loads(data)
    except json.JSONDecodeError as exc:
      raise ValueError(f'invalid JSON SSE data: {exc.msg}') from exc
    if not isinstance(event, dict):
      raise ValueError('SSE JSON data must be an object')

    event_type = event.get('event')
    request_id = event.get('request_id')
    if not isinstance(request_id, str) or not request_id:
      raise ValueError(f'{event_type!r} event has no request_id')
    self.request_ids.add(request_id)

    if event_type == 'start':
      if self.phase != 'initial':
        raise ValueError('start event is duplicated or out of order')
      self.start_count += 1
      self.start_time = received_at
      self.phase = 'started'
    elif event_type == 'token':
      if self.phase != 'started':
        raise ValueError('token event received outside the generation phase')
      text = event.get('text')
      if not isinstance(text, str):
        raise ValueError('token event text must be a string')
      self.token_times.append(received_at)
      if self.save_response:
        self.token_texts.append(text)
    elif event_type == 'end':
      if self.phase != 'started':
        raise ValueError('end event is duplicated or out of order')
      self.end_count += 1
      self.phase = 'ended'
    else:
      raise ValueError(f'unknown SSE event type: {event_type!r}')


def nearest_rank(values: Sequence[float], percentile: float) -> Optional[float]:
  if not values:
    return None
  if not 0.0 <= percentile <= 1.0:
    raise ValueError('percentile must be between 0 and 1')
  ordered = sorted(values)
  rank = max(1, math.ceil(percentile * len(ordered)))
  return ordered[rank - 1]


def metric_summary(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
  valid = [value for value in values if value is not None]
  if not valid:
    return {
      'mean': None,
      'min': None,
      'p50': None,
      'p90': None,
      'p95': None,
      'p99': None,
      'max': None,
    }
  return {
    'mean': statistics.fmean(valid),
    'min': min(valid),
    'p50': nearest_rank(valid, 0.50),
    'p90': nearest_rank(valid, 0.90),
    'p95': nearest_rank(valid, 0.95),
    'p99': nearest_rank(valid, 0.99),
    'max': max(valid),
  }


def flatten_metric(
  row: Dict[str, Any],
  prefix: str,
  values: Iterable[Optional[float]],
) -> None:
  for statistic, value in metric_summary(values).items():
    row[f'{prefix}_{statistic}_ms'] = value


async def iter_sse_data(content: aiohttp.StreamReader) -> AsyncIterator[str]:
  data_lines: List[str] = []
  async for raw_line in content:
    line = raw_line.decode('utf-8').rstrip('\r\n')
    if not line:
      if data_lines:
        yield '\n'.join(data_lines)
        data_lines.clear()
      continue
    if line.startswith(':'):
      continue

    field_name, separator, field_value = line.partition(':')
    if field_name != 'data':
      continue
    if separator and field_value.startswith(' '):
      field_value = field_value[1:]
    data_lines.append(field_value)

  if data_lines:
    yield '\n'.join(data_lines)


def base_result(
  run_name: str,
  spec: RequestSpec,
  concurrency: int,
) -> RequestResult:
  return RequestResult(
    run_name=run_name,
    scenario=spec.scenario,
    trial=spec.trial,
    concurrency=concurrency,
    request_index=spec.request_index,
    spec_id=spec.spec_id,
    prompt_id=spec.prompt_id,
    bucket=spec.bucket,
    input_tokens=spec.input_tokens,
    requested_output_tokens=spec.max_new_tokens,
    method=spec.method,
  )


def validate_sse_state(
  state: SSEState,
  expected_tokens: int,
  allow_early_stop: bool,
) -> Optional[Tuple[str, str]]:
  if state.start_count != 1:
    return 'missing_start', f'expected one start event, received {state.start_count}'
  if state.end_count != 1:
    return 'missing_end', f'expected one end event, received {state.end_count}'
  if state.done_count != 1:
    return 'missing_done', f'expected one [DONE], received {state.done_count}'
  if len(state.request_ids) != 1:
    return 'request_id_mismatch', f'received request IDs: {sorted(state.request_ids)}'

  received_tokens = len(state.token_times)
  if received_tokens < 1:
    return 'missing_tokens', 'no token event was received'
  if received_tokens > expected_tokens:
    return (
      'token_count_mismatch',
      f'expected at most {expected_tokens} tokens, received {received_tokens}',
    )
  if not allow_early_stop and received_tokens != expected_tokens:
    return (
      'token_count_mismatch',
      f'expected {expected_tokens} tokens, received {received_tokens}',
    )
  return None


async def fetch_request(
  session: aiohttp.ClientSession,
  url: str,
  run_name: str,
  spec: RequestSpec,
  concurrency: int,
  trial_started_at: float,
  allow_early_stop: bool,
  save_responses: bool,
) -> RequestResult:
  result = base_result(run_name, spec, concurrency)
  state = SSEState(save_response=save_responses)
  request_started_at = time.perf_counter()
  result.request_start_offset_ms = (request_started_at - trial_started_at) * 1000

  try:
    async with session.post(url, json=spec.payload()) as response:
      result.http_status = response.status
      if not 200 <= response.status < 300:
        body = (await response.text())[:500]
        result.error_type = f'http_{response.status // 100}xx'
        result.error_message = body or response.reason
        return result

      async for data in iter_sse_data(response.content):
        state.process(data, time.perf_counter())

  except asyncio.CancelledError:
    raise
  except asyncio.TimeoutError as exc:
    result.error_type = 'timeout'
    result.error_message = str(exc) or 'request timed out'
  except aiohttp.ClientConnectionError as exc:
    result.error_type = 'connection_error'
    result.error_message = str(exc)
  except UnicodeDecodeError as exc:
    result.error_type = 'invalid_sse_encoding'
    result.error_message = str(exc)
  except ValueError as exc:
    result.error_type = 'invalid_sse'
    result.error_message = str(exc)
  except aiohttp.ClientError as exc:
    result.error_type = 'client_error'
    result.error_message = str(exc)
  finally:
    completed_at = time.perf_counter()
    result.received_output_tokens = len(state.token_times)
    result.completion_offset_ms = (completed_at - trial_started_at) * 1000
    result.e2e_latency_ms = (completed_at - request_started_at) * 1000

  if result.error_type is not None:
    return result

  validation_error = validate_sse_state(
    state,
    spec.max_new_tokens,
    allow_early_stop,
  )
  if validation_error is not None:
    result.error_type, result.error_message = validation_error
    result.received_output_tokens = len(state.token_times)
    return result

  result.success = True
  result.received_output_tokens = len(state.token_times)
  result.server_request_id = next(iter(state.request_ids))
  if state.start_time is not None:
    result.start_event_ms = (state.start_time - request_started_at) * 1000
  first_token_at = state.token_times[0]
  result.ttft_ms = (first_token_at - request_started_at) * 1000

  if len(state.token_times) > 1:
    intervals = [
      (current - previous) * 1000
      for previous, current in zip(state.token_times, state.token_times[1:])
    ]
    result.tpot_ms = (
      (state.token_times[-1] - state.token_times[0])
      * 1000
      / (len(state.token_times) - 1)
    )
    result.itl_mean_ms = statistics.fmean(intervals)
    result.itl_p95_ms = nearest_rank(intervals, 0.95)
  if save_responses:
    result.generated_text = ''.join(state.token_texts)
  return result


async def run_request_batch(
  session: aiohttp.ClientSession,
  url: str,
  run_name: str,
  specs: Sequence[RequestSpec],
  concurrency: int,
  allow_early_stop: bool,
  save_responses: bool,
) -> Tuple[List[RequestResult], float]:
  queue: asyncio.Queue = asyncio.Queue()
  for request_index, spec in enumerate(specs):
    queue.put_nowait((request_index, spec))

  results: List[Optional[RequestResult]] = [None] * len(specs)
  trial_started_at = time.perf_counter()

  async def worker() -> None:
    while True:
      try:
        result_index, spec = queue.get_nowait()
      except asyncio.QueueEmpty:
        return
      try:
        results[result_index] = await fetch_request(
          session,
          url,
          run_name,
          spec,
          concurrency,
          trial_started_at,
          allow_early_stop,
          save_responses,
        )
      finally:
        queue.task_done()

  workers = [
    asyncio.create_task(worker())
    for _ in range(min(concurrency, len(specs)))
  ]
  await asyncio.gather(*workers)
  elapsed = time.perf_counter() - trial_started_at
  return [result for result in results if result is not None], elapsed


def parse_positive_int_list(value: str) -> Tuple[int, ...]:
  try:
    values = tuple(int(item.strip()) for item in value.split(','))
  except ValueError as exc:
    raise argparse.ArgumentTypeError('values must be comma-separated integers') from exc
  if not values or any(item < 1 for item in values):
    raise argparse.ArgumentTypeError('all values must be positive integers')
  if len(values) != len(set(values)):
    raise argparse.ArgumentTypeError('values must not contain duplicates')
  return values


def parse_scenarios(value: str) -> Tuple[str, ...]:
  if value == 'all':
    return ALL_SCENARIOS
  values = tuple(item.strip() for item in value.split(',') if item.strip())
  unknown = [item for item in values if item not in SCENARIOS]
  if unknown:
    raise argparse.ArgumentTypeError(
      f'unknown scenarios: {", ".join(unknown)}; choices: {", ".join(SCENARIOS)}'
    )
  if not values:
    raise argparse.ArgumentTypeError('at least one scenario is required')
  if len(values) != len(set(values)):
    raise argparse.ArgumentTypeError('scenarios must not contain duplicates')
  return values


def load_workload(
  workload_path: Path,
  metadata_path: Path,
) -> Tuple[List[PromptRecord], Dict[str, Any], str]:
  raw = workload_path.read_bytes()
  digest = hashlib.sha256(raw).hexdigest()
  metadata = json.loads(metadata_path.read_text(encoding='utf-8'))

  expected_digest = metadata.get('output', {}).get('sha256')
  if expected_digest and expected_digest != digest:
    raise ValueError(
      f'workload checksum mismatch: expected {expected_digest}, got {digest}'
    )

  prompts = []
  prompt_ids = set()
  for line_number, line in enumerate(raw.decode('utf-8').splitlines(), start=1):
    if not line.strip():
      continue
    try:
      row = json.loads(line)
      prompt = PromptRecord(
        prompt_id=str(row['prompt_id']),
        text=str(row['text']),
        bucket=str(row['bucket']),
        token_count=int(row['token_count']),
      )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
      raise ValueError(f'invalid workload row {line_number}: {exc}') from exc
    if not prompt.text or prompt.token_count < 1:
      raise ValueError(f'invalid prompt content on workload row {line_number}')
    if prompt.prompt_id in prompt_ids:
      raise ValueError(f'duplicate prompt_id on workload row {line_number}')
    prompt_ids.add(prompt.prompt_id)
    prompts.append(prompt)

  if not prompts:
    raise ValueError('workload contains no prompts')
  return prompts, metadata, digest


def prompts_by_bucket(prompts: Sequence[PromptRecord]) -> Dict[str, List[PromptRecord]]:
  grouped: Dict[str, List[PromptRecord]] = {}
  for prompt in prompts:
    grouped.setdefault(prompt.bucket, []).append(prompt)
  return grouped


def stable_seed(seed: int, *parts: Any) -> int:
  encoded = ':'.join([str(seed), *(str(part) for part in parts)]).encode('utf-8')
  return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big')


def build_request_specs(
  grouped_prompts: Dict[str, List[PromptRecord]],
  scenario: Scenario,
  trial: int,
  num_requests: int,
  seed: int,
  method: str,
  temperature: float,
  top_p: float,
  top_k: int,
  model_max_length: Optional[int],
) -> List[RequestSpec]:
  bucket_names = tuple(bucket for bucket, _ in scenario.bucket_outputs)
  for bucket in bucket_names:
    if not grouped_prompts.get(bucket):
      raise ValueError(f'scenario {scenario.name} requires empty bucket {bucket!r}')

  rng = random.Random(stable_seed(seed, scenario.name, trial))
  if len(bucket_names) == 1:
    request_buckets = [bucket_names[0]] * num_requests
  else:
    if len(scenario.bucket_weights) != len(bucket_names):
      raise ValueError(f'scenario {scenario.name} has invalid bucket weights')
    weight_total = sum(scenario.bucket_weights)
    exact_counts = [
      num_requests * weight / weight_total
      for weight in scenario.bucket_weights
    ]
    bucket_counts = [math.floor(count) for count in exact_counts]
    remainder = num_requests - sum(bucket_counts)
    remainder_order = sorted(
      range(len(bucket_names)),
      key=lambda index: exact_counts[index] - bucket_counts[index],
      reverse=True,
    )
    for index in remainder_order[:remainder]:
      bucket_counts[index] += 1
    request_buckets = [
      bucket
      for bucket, count in zip(bucket_names, bucket_counts)
      for _ in range(count)
    ]
    rng.shuffle(request_buckets)

  shuffled_pools: Dict[str, List[PromptRecord]] = {}
  pool_positions: Dict[str, int] = {}

  def next_prompt(bucket: str) -> PromptRecord:
    pool = shuffled_pools.get(bucket)
    position = pool_positions.get(bucket, 0)
    if pool is None or position >= len(pool):
      pool = list(grouped_prompts[bucket])
      rng.shuffle(pool)
      shuffled_pools[bucket] = pool
      position = 0
    prompt = pool[position]
    pool_positions[bucket] = position + 1
    return prompt

  specs = []
  for request_index, bucket in enumerate(request_buckets):
    prompt = next_prompt(bucket)
    max_new_tokens = scenario.output_for(bucket)
    if (
      model_max_length is not None
      and prompt.token_count + max_new_tokens > model_max_length
    ):
      raise ValueError(
        f'{prompt.prompt_id} exceeds model context limit: '
        f'{prompt.token_count}+{max_new_tokens}>{model_max_length}'
      )
    specs.append(
      RequestSpec(
        spec_id=f'{scenario.name}:t{trial}:r{request_index}',
        scenario=scenario.name,
        trial=trial,
        request_index=request_index,
        prompt_id=prompt.prompt_id,
        prompt=prompt.text,
        bucket=bucket,
        input_tokens=prompt.token_count,
        max_new_tokens=max_new_tokens,
        method=method,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
      )
    )
  return specs


def summarize_trial(
  run_name: str,
  scenario: str,
  trial: int,
  concurrency: int,
  elapsed: float,
  results: Sequence[RequestResult],
) -> Dict[str, Any]:
  successful = [result for result in results if result.success]
  row: Dict[str, Any] = {
    'run_name': run_name,
    'scenario': scenario,
    'trial': trial,
    'concurrency': concurrency,
    'attempted_requests': len(results),
    'successful_requests': len(successful),
    'failed_requests': len(results) - len(successful),
    'error_rate': (
      (len(results) - len(successful)) / len(results) if results else 1.0
    ),
    'elapsed_seconds': elapsed,
    'request_throughput_per_s': len(successful) / elapsed if elapsed else None,
    'input_token_throughput_per_s': (
      sum(result.input_tokens for result in successful) / elapsed if elapsed else None
    ),
    'output_token_throughput_per_s': (
      sum(result.received_output_tokens for result in successful) / elapsed
      if elapsed else None
    ),
  }
  flatten_metric(row, 'ttft', (result.ttft_ms for result in successful))
  flatten_metric(row, 'e2e', (result.e2e_latency_ms for result in successful))
  flatten_metric(row, 'tpot', (result.tpot_ms for result in successful))
  flatten_metric(row, 'itl', (result.itl_mean_ms for result in successful))
  return row


def summarize_run(
  trials: Sequence[Dict[str, Any]],
  results: Sequence[RequestResult],
) -> List[Dict[str, Any]]:
  keys = sorted({(row['scenario'], row['concurrency']) for row in trials})
  summaries = []
  for scenario, concurrency in keys:
    group_trials = [
      row for row in trials
      if row['scenario'] == scenario and row['concurrency'] == concurrency
    ]
    group_results = [
      result for result in results
      if result.scenario == scenario and result.concurrency == concurrency
    ]
    successful = [result for result in group_results if result.success]

    def trial_values(name: str) -> List[float]:
      return [row[name] for row in group_trials if row.get(name) is not None]

    request_throughputs = trial_values('request_throughput_per_s')
    output_throughputs = trial_values('output_token_throughput_per_s')
    summary: Dict[str, Any] = {
      'scenario': scenario,
      'concurrency': concurrency,
      'repeats': len(group_trials),
      'attempted_requests': len(group_results),
      'successful_requests': len(successful),
      'failed_requests': len(group_results) - len(successful),
      'error_rate': (
        (len(group_results) - len(successful)) / len(group_results)
        if group_results else 1.0
      ),
      'request_throughput_median_per_s': (
        statistics.median(request_throughputs) if request_throughputs else None
      ),
      'request_throughput_min_per_s': (
        min(request_throughputs) if request_throughputs else None
      ),
      'request_throughput_max_per_s': (
        max(request_throughputs) if request_throughputs else None
      ),
      'output_token_throughput_median_per_s': (
        statistics.median(output_throughputs) if output_throughputs else None
      ),
      'output_token_throughput_min_per_s': (
        min(output_throughputs) if output_throughputs else None
      ),
      'output_token_throughput_max_per_s': (
        max(output_throughputs) if output_throughputs else None
      ),
    }
    flatten_metric(summary, 'ttft', (result.ttft_ms for result in successful))
    flatten_metric(summary, 'e2e', (result.e2e_latency_ms for result in successful))
    flatten_metric(summary, 'tpot', (result.tpot_ms for result in successful))
    summaries.append(summary)
  return summaries


def write_json(path: Path, value: Any) -> None:
  path.write_text(
    json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
  )


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
  with path.open('w', encoding='utf-8') as output_file:
    for row in rows:
      output_file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
  if not rows:
    path.write_text('', encoding='utf-8')
    return
  fieldnames = list(rows[0])
  with path.open('w', encoding='utf-8', newline='') as output_file:
    writer = csv.DictWriter(output_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def command_output(command: Sequence[str]) -> Optional[str]:
  try:
    completed = subprocess.run(
      command,
      check=True,
      capture_output=True,
      text=True,
      timeout=5,
    )
  except (OSError, subprocess.SubprocessError):
    return None
  return completed.stdout.strip()


def package_version(name: str) -> Optional[str]:
  try:
    return importlib_metadata.version(name)
  except importlib_metadata.PackageNotFoundError:
    return None


def environment_info() -> Dict[str, Any]:
  git_status = command_output(('git', 'status', '--porcelain'))
  gpu_info = command_output((
    'nvidia-smi',
    '--query-gpu=name,memory.total,driver_version',
    '--format=csv,noheader',
  ))
  return {
    'python': sys.version,
    'platform': platform.platform(),
    'hostname': platform.node(),
    'packages': {
      'aiohttp': package_version('aiohttp'),
      'datasets': package_version('datasets'),
      'torch': package_version('torch'),
      'transformers': package_version('transformers'),
    },
    'git_commit': command_output(('git', 'rev-parse', 'HEAD')),
    'git_dirty': bool(git_status) if git_status is not None else None,
    'gpu': gpu_info.splitlines() if gpu_info else None,
  }


def format_number(value: Optional[float], width: int = 10) -> str:
  return f'{value:{width}.2f}' if value is not None else f'{"-":>{width}}'


def print_summary(summaries: Sequence[Dict[str, Any]]) -> None:
  print('\n=== PageBrain benchmark summary ===')
  print(
    f'{"scenario":<16} {"conc":>5} {"success":>11} '
    f'{"req/s":>10} {"out tok/s":>10} {"TTFT p95":>10} {"E2E p95":>10}'
  )
  for row in summaries:
    success = f'{row["successful_requests"]}/{row["attempted_requests"]}'
    print(
      f'{row["scenario"]:<16} {row["concurrency"]:>5} {success:>11} '
      f'{format_number(row["request_throughput_median_per_s"])} '
      f'{format_number(row["output_token_throughput_median_per_s"])} '
      f'{format_number(row["ttft_p95_ms"])} '
      f'{format_number(row["e2e_p95_ms"])}'
    )


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description='Benchmark the PageBrain /generate SSE endpoint.',
  )
  parser.add_argument('--url', default=DEFAULT_URL, help='PageBrain endpoint URL')
  parser.add_argument(
    '--workload',
    type=Path,
    default=DEFAULT_WORKLOAD,
    help=f'prepared workload JSONL (default: {DEFAULT_WORKLOAD})',
  )
  parser.add_argument(
    '--workload-metadata',
    type=Path,
    help='workload metadata JSON; defaults to WORKLOAD with .metadata.json suffix',
  )
  parser.add_argument(
    '--output-dir',
    type=Path,
    default=DEFAULT_OUTPUT_DIR,
    help=f'parent result directory (default: {DEFAULT_OUTPUT_DIR})',
  )
  parser.add_argument('--run-name', help='result subdirectory name')
  parser.add_argument('--preset', choices=PRESETS, default='smoke')
  parser.add_argument(
    '--scenarios',
    type=parse_scenarios,
    default=DEFAULT_SCENARIOS,
    help='comma-separated scenarios or all (default: short,balanced)',
  )
  parser.add_argument(
    '--concurrency',
    type=parse_positive_int_list,
    help='comma-separated concurrency values; overrides preset',
  )
  parser.add_argument('--num-requests', type=int, help='requests per measured trial')
  parser.add_argument('--warmup-requests', type=int, help='warm-up requests per condition')
  parser.add_argument('--repeats', type=int, help='measured repeats per condition')
  parser.add_argument('--cooldown-seconds', type=float, help='delay between trials')
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--method', choices=('greedy', 'top_p', 'top_k'), default='greedy')
  parser.add_argument('--temperature', type=float, default=0.8)
  parser.add_argument('--top-p', type=float, default=0.9)
  parser.add_argument('--top-k', type=int, default=50)
  parser.add_argument('--timeout', type=float, default=120.0)
  parser.add_argument('--connect-timeout', type=float, default=10.0)
  parser.add_argument('--max-error-rate', type=float, default=0.0)
  parser.add_argument('--allow-early-stop', action='store_true')
  parser.add_argument('--save-responses', action='store_true')
  parser.add_argument('--skip-preflight', action='store_true')
  parser.add_argument('--quiet', action='store_true')
  return parser


def effective_options(args: argparse.Namespace) -> Dict[str, Any]:
  preset = PRESETS[args.preset]
  options = {
    'concurrency': args.concurrency or preset.concurrency,
    'num_requests': (
      args.num_requests if args.num_requests is not None else preset.num_requests
    ),
    'warmup_requests': (
      args.warmup_requests
      if args.warmup_requests is not None
      else preset.warmup_requests
    ),
    'repeats': args.repeats if args.repeats is not None else preset.repeats,
    'cooldown_seconds': (
      args.cooldown_seconds
      if args.cooldown_seconds is not None
      else preset.cooldown_seconds
    ),
  }
  if options['num_requests'] < 1:
    raise ValueError('--num-requests must be at least 1')
  if options['warmup_requests'] < 0:
    raise ValueError('--warmup-requests must be non-negative')
  if options['repeats'] < 1:
    raise ValueError('--repeats must be at least 1')
  if options['cooldown_seconds'] < 0:
    raise ValueError('--cooldown-seconds must be non-negative')
  if args.timeout <= 0 or args.connect_timeout <= 0:
    raise ValueError('timeouts must be positive')
  if not 0.0 <= args.max_error_rate <= 1.0:
    raise ValueError('--max-error-rate must be between 0 and 1')
  if args.temperature <= 0:
    raise ValueError('--temperature must be positive')
  if not 0.0 < args.top_p <= 1.0:
    raise ValueError('--top-p must be in (0, 1]')
  if args.top_k < 1:
    raise ValueError('--top-k must be at least 1')
  return options


async def benchmark(args: argparse.Namespace) -> int:
  options = effective_options(args)
  workload_path = args.workload.expanduser().resolve()
  metadata_path = (
    args.workload_metadata.expanduser().resolve()
    if args.workload_metadata
    else workload_path.with_suffix('.metadata.json')
  )
  prompts, workload_metadata, workload_sha256 = load_workload(
    workload_path,
    metadata_path,
  )
  grouped = prompts_by_bucket(prompts)
  model_max_length = workload_metadata.get('tokenizer', {}).get('model_max_length')
  if not isinstance(model_max_length, int) or model_max_length > 1_000_000:
    model_max_length = None

  run_name = args.run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
  if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
    raise ValueError('--run-name must be a single directory name')
  run_dir = (args.output_dir.expanduser() / run_name).resolve()
  if run_dir.exists() and any(run_dir.iterdir()):
    raise ValueError(f'result directory is not empty: {run_dir}')
  run_dir.mkdir(parents=True, exist_ok=True)

  scenario_names = tuple(args.scenarios)
  manifests: Dict[Tuple[str, int], List[RequestSpec]] = {}
  for scenario_name in scenario_names:
    scenario = SCENARIOS[scenario_name]
    for trial in range(options['repeats']):
      manifests[(scenario_name, trial)] = build_request_specs(
        grouped,
        scenario,
        trial,
        options['num_requests'],
        args.seed,
        args.method,
        args.temperature,
        args.top_p,
        args.top_k,
        model_max_length,
      )

  write_jsonl(
    run_dir / 'workload_manifest.jsonl',
    (asdict(spec) for specs in manifests.values() for spec in specs),
  )
  run_config = {
    'schema_version': 1,
    'created_at': datetime.now(timezone.utc).isoformat(),
    'run_name': run_name,
    'target': 'pagebrain',
    'load_mode': 'closed-loop',
    'url': args.url,
    'preset': args.preset,
    'scenarios': scenario_names,
    'effective_options': options,
    'generation': {
      'method': args.method,
      'temperature': args.temperature,
      'top_p': args.top_p,
      'top_k': args.top_k,
      'allow_early_stop': args.allow_early_stop,
    },
    'timeouts': {
      'total_seconds': args.timeout,
      'connect_seconds': args.connect_timeout,
    },
    'workload': {
      'path': str(workload_path),
      'metadata_path': str(metadata_path),
      'sha256': workload_sha256,
      'rows': len(prompts),
      'bucket_counts': {
        bucket: len(items) for bucket, items in sorted(grouped.items())
      },
      'source': workload_metadata.get('source'),
      'tokenizer': workload_metadata.get('tokenizer'),
    },
    'environment': environment_info(),
  }
  write_json(run_dir / 'run_config.json', run_config)

  timeout = aiohttp.ClientTimeout(total=args.timeout, connect=args.connect_timeout)
  all_results: List[RequestResult] = []
  trial_rows: List[Dict[str, Any]] = []

  if not args.skip_preflight:
    first_spec = replace(
      manifests[(scenario_names[0], 0)][0],
      spec_id='preflight',
      trial=-2,
      request_index=0,
      max_new_tokens=1,
    )
    if not args.quiet:
      print(f'Preflight: {args.url}')
    connector = aiohttp.TCPConnector(limit=1)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
      preflight, _ = await run_request_batch(
        session,
        args.url,
        run_name,
        [first_spec],
        1,
        args.allow_early_stop,
        False,
      )
    if not preflight[0].success:
      raise RuntimeError(
        f'preflight failed: {preflight[0].error_type}: '
        f'{preflight[0].error_message}'
      )

  for scenario_name in scenario_names:
    scenario = SCENARIOS[scenario_name]
    warmup_specs = build_request_specs(
      grouped,
      scenario,
      -1,
      options['warmup_requests'],
      args.seed,
      args.method,
      args.temperature,
      args.top_p,
      args.top_k,
      model_max_length,
    ) if options['warmup_requests'] else []

    for concurrency in options['concurrency']:
      if not args.quiet:
        print(
          f'\nScenario={scenario_name} concurrency={concurrency} '
          f'warmup={len(warmup_specs)}'
        )
      connector = aiohttp.TCPConnector(limit=concurrency)
      async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        if warmup_specs:
          warmup_results, _ = await run_request_batch(
            session,
            args.url,
            run_name,
            warmup_specs,
            concurrency,
            args.allow_early_stop,
            False,
          )
          failed_warmups = [result for result in warmup_results if not result.success]
          if failed_warmups:
            first_failure = failed_warmups[0]
            raise RuntimeError(
              f'warm-up failed for {scenario_name}/c{concurrency}: '
              f'{first_failure.error_type}: {first_failure.error_message}'
            )

        for trial in range(options['repeats']):
          if not args.quiet:
            print(
              f'  Trial {trial + 1}/{options["repeats"]}: '
              f'{options["num_requests"]} requests...',
              flush=True,
            )
          results, elapsed = await run_request_batch(
            session,
            args.url,
            run_name,
            manifests[(scenario_name, trial)],
            concurrency,
            args.allow_early_stop,
            args.save_responses,
          )
          all_results.extend(results)
          trial_row = summarize_trial(
            run_name,
            scenario_name,
            trial,
            concurrency,
            elapsed,
            results,
          )
          trial_rows.append(trial_row)
          if not args.quiet:
            print(
              f'    success={trial_row["successful_requests"]}/'
              f'{trial_row["attempted_requests"]} '
              f'req/s={trial_row["request_throughput_per_s"]:.2f} '
              f'out_tok/s={trial_row["output_token_throughput_per_s"]:.2f}'
            )
          if options['cooldown_seconds'] and trial + 1 < options['repeats']:
            await asyncio.sleep(options['cooldown_seconds'])

  summaries = summarize_run(trial_rows, all_results)
  request_rows = [asdict(result) for result in all_results]
  failure_rows = [row for row in request_rows if not row['success']]
  write_csv(run_dir / 'requests.csv', request_rows)
  write_csv(run_dir / 'trials.csv', trial_rows)
  write_csv(run_dir / 'summary.csv', summaries)
  write_json(run_dir / 'summary.json', summaries)
  write_jsonl(run_dir / 'failures.jsonl', failure_rows)
  print_summary(summaries)
  print(f'\nResults saved to: {run_dir}')

  error_rate = (
    len(failure_rows) / len(request_rows) if request_rows else 1.0
  )
  if error_rate > args.max_error_rate:
    print(
      f'Error rate {error_rate:.2%} exceeds allowed '
      f'{args.max_error_rate:.2%}.',
      file=sys.stderr,
    )
    return 2
  return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    return asyncio.run(benchmark(args))
  except KeyboardInterrupt:
    print('Benchmark interrupted.', file=sys.stderr)
    return 130
  except (OSError, ValueError, RuntimeError) as exc:
    print(f'Benchmark failed: {exc}', file=sys.stderr)
    return 1


if __name__ == '__main__':
  raise SystemExit(main())
