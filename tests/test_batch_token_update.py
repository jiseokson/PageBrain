"""Minimal CPU regression tests for the PageBrain concurrent-batch token fix.

Run from the repository root with the source tree on PYTHONPATH:

    PYTHONPATH=src python -m pytest tests/test_batch_token_update.py -q

No model weights, no NPU and no network are needed.
"""
from __future__ import annotations

import asyncio
from argparse import Namespace

import pytest
import torch

from pagebrain.config import PageBrainConfig
from pagebrain.engine import Engine, EngineRequest
from pagebrain.schedule import Scheduler
from pagebrain.sequence import Sequence, SequenceGroup


class FakeTokenizer:
  """Mimic GPT-2 batch_decode: flat ids => one sequence, nested => per sample."""

  def batch_decode(self, sequences):
    if sequences and isinstance(sequences[0], int):
      return ['flat-single-sequence']
    return [f'tok{int(sequence[0])}' for sequence in sequences]


class FakeExecutor:
  def __init__(self):
    self.calls = 0

  def step(self, seq_group):
    self.calls += 1
    return torch.tensor(
      [5000 + self.calls * 10 + index for index in range(len(seq_group.seqs))],
      dtype=torch.long,
    )


class FakeCacheManager:
  def __init__(self):
    self.freed = []

  def free(self, seq_ids):
    self.freed.extend(seq_ids)


def make_engine():
  config = PageBrainConfig(Namespace(
    host='127.0.0.1', port=0, model='unused', device='cpu',
  ))
  engine = Engine(config)
  engine.tokenizer = FakeTokenizer()
  engine.scheduler = Scheduler(config)
  engine.executor = FakeExecutor()
  engine.cache_manager = FakeCacheManager()
  return engine, config


def make_sequence(prompt='hello', max_new_tokens=2, prompt_ids=(11, 12)):
  seq = Sequence(
    prompt, max_new_tokens, 'greedy', 1.0, None, None, asyncio.Event(),
  )
  seq.token_buffer.extend(prompt_ids)
  return seq


def test_engine_step_advances_every_sequence_in_batch():
  engine, config = make_engine()
  sequences = [make_sequence('a'), make_sequence('b'), make_sequence('c')]
  for seq in sequences:
    engine.scheduler.add([seq])

  asyncio.run(engine.step())

  assert len(sequences) == 3
  for sequence in sequences:
    assert len(sequence.gen_tokens) == 1
    assert len(sequence.token_buffer) == 1
    assert sequence.input_len == 1
  assert engine.executor.calls == 1

  asyncio.run(engine.step())

  for sequence in sequences:
    assert len(sequence.gen_tokens) == 2
    assert sequence.done is True
  assert len(engine.cache_manager.freed) == 3
  assert engine.executor.calls == 2


def test_sequence_group_update_rejects_truncated_token_texts():
  sequences = [make_sequence('a'), make_sequence('b')]
  for sequence in sequences:
    sequence.input_len = 2
  group = SequenceGroup(sequences, device='cpu')
  with pytest.raises(RuntimeError, match='batch token decode mismatch'):
    group.update(torch.tensor([41, 42]), ['only-one-text'])


def test_sequence_group_update_advances_all_sequences():
  sequences = [make_sequence('a'), make_sequence('b')]
  for sequence in sequences:
    sequence.input_len = 2
  group = SequenceGroup(sequences, device='cpu')
  group.update(torch.tensor([41, 42]), ['tok41', 'tok42'])
  assert [sequence.gen_tokens for sequence in sequences] == [['tok41'], ['tok42']]
  assert [sequence.token_buffer for sequence in sequences] == [[41], [42]]
  assert [sequence.input_len for sequence in sequences] == [1, 1]


def test_sse_token_text_uses_reply_index():
  config = PageBrainConfig(Namespace(
    host='127.0.0.1', port=0, model='unused', device='cpu',
  ))
  engine = Engine(config)
  request = EngineRequest(
    prompt='delivery-test',
    max_new_tokens=3,
    method='greedy',
    temperature=1.0,
    top_p=None,
    top_k=None,
  )

  async def run():
    generator = engine.add_request(request)
    await generator.__anext__()
    sequence = await engine.seq_queue.get()
    sequence.gen_tokens = ['TOKEN_A', 'TOKEN_B', 'TOKEN_C']
    sequence.reply_idx = 0
    sequence.done = True
    sequence.event.set()
    texts = []
    async for chunk in generator:
      if not chunk.startswith('data: '):
        continue
      import json
      data = chunk[6:].strip()
      if data == '[DONE]':
        continue
      event = json.loads(data)
      if event.get('event') == 'token':
        texts.append(event.get('text'))
    return texts

  assert asyncio.run(run()) == ['TOKEN_A', 'TOKEN_B', 'TOKEN_C']
