import asyncio
import hashlib
import json
import socket

from aiohttp import web
import pytest

from benchmarks.benchmark import (
  PromptRecord,
  SCENARIOS,
  SSEState,
  benchmark,
  build_parser,
  build_request_specs,
  load_workload,
  metric_summary,
  nearest_rank,
  parse_scenarios,
  validate_sse_state,
)


def test_nearest_rank_stays_within_observed_values():
  values = [1.0, 2.0]

  assert nearest_rank(values, 0.50) == 1.0
  assert nearest_rank(values, 0.95) == 2.0
  assert metric_summary(values)['p99'] == 2.0


def test_sse_state_accepts_pagebrain_event_sequence():
  state = SSEState(save_response=True)

  state.process('{"event":"start","request_id":"req-1"}', 1.0)
  state.process('{"event":"token","request_id":"req-1","text":"a"}', 2.0)
  state.process('{"event":"token","request_id":"req-1","text":"b"}', 3.0)
  state.process('{"event":"end","request_id":"req-1"}', 4.0)
  state.process('[DONE]', 5.0)

  assert validate_sse_state(state, expected_tokens=2, allow_early_stop=False) is None
  assert state.token_texts == ['a', 'b']


def test_sse_state_rejects_out_of_order_token():
  state = SSEState(save_response=False)

  with pytest.raises(ValueError, match='outside the generation phase'):
    state.process('{"event":"token","request_id":"req-1","text":"a"}', 1.0)


def test_load_workload_validates_checksum(tmp_path):
  workload_path = tmp_path / 'workload.jsonl'
  row = {
    'prompt_id': 'prompt-1',
    'text': 'hello',
    'bucket': 'short',
    'token_count': 1,
  }
  content = json.dumps(row) + '\n'
  workload_path.write_text(content, encoding='utf-8')
  metadata_path = tmp_path / 'workload.metadata.json'
  metadata_path.write_text(
    json.dumps({'output': {'sha256': hashlib.sha256(content.encode()).hexdigest()}}),
    encoding='utf-8',
  )

  prompts, _, digest = load_workload(workload_path, metadata_path)

  assert prompts == [PromptRecord('prompt-1', 'hello', 'short', 1)]
  assert digest == hashlib.sha256(content.encode()).hexdigest()

  metadata_path.write_text(
    json.dumps({'output': {'sha256': 'incorrect'}}),
    encoding='utf-8',
  )
  with pytest.raises(ValueError, match='checksum mismatch'):
    load_workload(workload_path, metadata_path)


def test_build_request_specs_is_deterministic_and_cycles_prompts():
  grouped = {
    'short': [
      PromptRecord('a', 'alpha', 'short', 3),
      PromptRecord('b', 'beta', 'short', 4),
    ]
  }
  kwargs = {
    'grouped_prompts': grouped,
    'scenario': SCENARIOS['short'],
    'trial': 0,
    'num_requests': 5,
    'seed': 42,
    'method': 'greedy',
    'temperature': 0.8,
    'top_p': 0.9,
    'top_k': 50,
    'model_max_length': 1024,
  }

  first = build_request_specs(**kwargs)
  second = build_request_specs(**kwargs)

  assert first == second
  assert len(first) == 5
  assert {spec.prompt_id for spec in first} == {'a', 'b'}
  assert all(spec.max_new_tokens == 32 for spec in first)


def test_parse_scenarios_supports_all_and_rejects_duplicates():
  assert set(parse_scenarios('all')) == set(SCENARIOS)
  with pytest.raises(Exception, match='duplicates'):
    parse_scenarios('short,short')


def test_benchmark_runs_end_to_end_against_pagebrain_sse_shape(tmp_path):
  async def run_test():
    request_counter = 0

    async def generate(request):
      nonlocal request_counter
      request_counter += 1
      request_id = f'req-{request_counter}'
      payload = await request.json()
      events = [
        {'event': 'start', 'request_id': request_id},
        *[
          {'event': 'token', 'request_id': request_id, 'text': 'x'}
          for _ in range(payload['max_new_tokens'])
        ],
        {'event': 'end', 'request_id': request_id},
      ]
      body = ''.join(
        f'data: {json.dumps(event)}\n\n'
        for event in events
      ) + 'data: [DONE]\n\n'
      return web.Response(text=body, content_type='text/event-stream')

    app = web.Application()
    app.router.add_post('/generate', generate)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as reservation:
      reservation.bind(('127.0.0.1', 0))
      port = reservation.getsockname()[1]
    site = web.TCPSite(runner, '127.0.0.1', port)
    await site.start()

    workload_path = tmp_path / 'workload.jsonl'
    content = json.dumps({
      'prompt_id': 'prompt-1',
      'text': 'a short benchmark prompt',
      'bucket': 'short',
      'token_count': 4,
    }) + '\n'
    workload_path.write_text(content, encoding='utf-8')
    metadata_path = tmp_path / 'workload.metadata.json'
    metadata_path.write_text(json.dumps({
      'output': {'sha256': hashlib.sha256(content.encode()).hexdigest()},
      'tokenizer': {'model_max_length': 1024},
    }), encoding='utf-8')

    args = build_parser().parse_args([
      '--url', f'http://127.0.0.1:{port}/generate',
      '--workload', str(workload_path),
      '--output-dir', str(tmp_path / 'results'),
      '--run-name', 'test-run',
      '--scenarios', 'short',
      '--concurrency', '2',
      '--num-requests', '3',
      '--warmup-requests', '1',
      '--repeats', '1',
      '--quiet',
    ])
    try:
      exit_code = await benchmark(args)
    finally:
      await runner.cleanup()

    run_dir = tmp_path / 'results' / 'test-run'
    assert exit_code == 0
    assert request_counter == 5  # preflight + warm-up + 3 measured requests
    assert (run_dir / 'requests.csv').is_file()
    assert (run_dir / 'trials.csv').is_file()
    assert (run_dir / 'summary.json').is_file()
    summary = json.loads((run_dir / 'summary.json').read_text())
    assert summary[0]['successful_requests'] == 3
    assert summary[0]['failed_requests'] == 0

  asyncio.run(run_test())
