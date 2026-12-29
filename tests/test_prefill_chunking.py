"""CPU tests for chunked prefill of prompts longer than MAX_PREFILL_LEN.

Run from the repository root with the source tree on PYTHONPATH:

    PYTHONPATH=src python -m pytest tests/test_prefill_chunking.py -q

No model weights from disk, no NPU, no network.  The last test builds a tiny
random GPT-2 in memory and checks that two 256-token chunks produce the same
last-position logits as one 512-token prefill.
"""
from __future__ import annotations

import asyncio
from argparse import Namespace

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from pagebrain.block import BlockManager
from pagebrain.cache import CacheManager
from pagebrain.config import PageBrainConfig
from pagebrain.engine import Engine
from pagebrain.executor import Executor
from pagebrain.schedule import Scheduler
from pagebrain.sequence import Sequence, SequenceGroup


class FakeTokenizer:
  def batch_decode(self, sequences):
    return [f'tok{int(sequence[0])}' for sequence in sequences]


class FakeExecutor:
  def __init__(self):
    self.calls = 0
    self.input_positions = []

  def step(self, seq_group):
    self.calls += 1
    self.input_positions.append(seq_group.input_pos.tolist())
    return torch.tensor(
      [5000 + self.calls * 10 + index for index in range(len(seq_group.seqs))],
      dtype=torch.long,
    )


class FakeCacheManager:
  def __init__(self):
    self.freed = []

  def free(self, seq_ids):
    self.freed.extend(seq_ids)


def make_engine(max_prefill_len):
  config = PageBrainConfig(Namespace(
    host='127.0.0.1', port=0, model='unused', device='cpu',
  ))
  config.MAX_PREFILL_LEN = max_prefill_len
  engine = Engine(config)
  engine.tokenizer = FakeTokenizer()
  engine.scheduler = Scheduler(config)
  engine.executor = FakeExecutor()
  engine.cache_manager = FakeCacheManager()
  return engine


def make_sequence(prompt_ids, max_new_tokens):
  seq = Sequence(
    'chunk-test', max_new_tokens, 'greedy', 1.0, None, None, asyncio.Event(),
  )
  seq.token_buffer.extend(prompt_ids)
  return seq


def test_prefill_chunks_until_prompt_tail_is_consumed():
  engine = make_engine(max_prefill_len=4)
  seq = make_sequence(range(100, 110), max_new_tokens=2)
  engine.scheduler.add([seq])

  asyncio.run(engine.step())
  assert seq.gen_tokens == []
  assert len(seq.token_buffer) == 6
  assert seq.cache_len == 4
  assert seq.input_len == 1
  assert engine.executor.input_positions[-1] == [[0, 4]]

  asyncio.run(engine.step())
  assert seq.gen_tokens == []
  assert len(seq.token_buffer) == 2
  assert seq.cache_len == 8
  assert seq.input_len == 1
  assert engine.executor.input_positions[-1] == [[4, 4]]

  asyncio.run(engine.step())
  assert len(seq.gen_tokens) == 1
  assert len(seq.token_buffer) == 1
  assert seq.cache_len == 10
  assert seq.input_len == 1
  assert engine.executor.input_positions[-1] == [[8, 2]]

  asyncio.run(engine.step())
  assert len(seq.gen_tokens) == 2
  assert seq.done is True
  assert seq.id in engine.cache_manager.freed
  assert engine.executor.input_positions[-1] == [[10, 1]]


def test_prompt_at_prefill_limit_is_not_chunked():
  engine = make_engine(max_prefill_len=4)
  seq = make_sequence(range(200, 204), max_new_tokens=2)
  engine.scheduler.add([seq])

  asyncio.run(engine.step())
  assert len(seq.gen_tokens) == 1
  assert seq.cache_len == 4
  assert engine.executor.input_positions[-1] == [[0, 4]]

  asyncio.run(engine.step())
  assert len(seq.gen_tokens) == 2
  assert seq.done is True
  assert engine.executor.input_positions[-1] == [[4, 1]]


def make_executor(base_model):
  config = PageBrainConfig(Namespace(
    host='127.0.0.1', port=0, model='unused', device='cpu',
  ))
  config.num_blocks = 64
  config.num_layers = 2
  config.num_heads = 2
  config.d_head = 16
  config.page_size = 32
  config.dtype = torch.float32
  cache_manager = CacheManager(BlockManager(config), config)
  return Executor(base_model=base_model, cache_manager=cache_manager, config=config)


def tiny_gpt2():
  torch.manual_seed(0)
  config = GPT2Config(
    vocab_size=64,
    n_positions=1024,
    n_ctx=1024,
    n_embd=32,
    n_layer=2,
    n_head=2,
    n_inner=64,
    resid_pdrop=0.0,
    embd_pdrop=0.0,
    attn_pdrop=0.0,
    use_cache=False,
  )
  model = GPT2LMHeadModel(config)
  model.eval()
  return model


def last_logits(executor, seq):
  group = SequenceGroup([seq], device='cpu')
  with torch.no_grad():
    logits = executor.model(
      input_ids=group.input_ids,
      seq_ids=group.seq_ids,
      input_pos=group.input_pos,
      cache_pos=group.cache_pos,
    )
  return logits[0, -1]


def test_two_chunk_prefill_matches_one_shot_logits():
  base_model = tiny_gpt2()
  prompt_ids = [(index * 7 + 3) % 64 for index in range(512)]

  full_seq = make_sequence(prompt_ids, max_new_tokens=1)
  full_seq.input_len = 512
  full_last = last_logits(make_executor(base_model), full_seq)

  chunk_seq = make_sequence(prompt_ids, max_new_tokens=1)
  chunk_seq.input_len = 256
  chunk_executor = make_executor(base_model)
  first_group = SequenceGroup([chunk_seq], device='cpu')
  with torch.no_grad():
    first_out = chunk_executor.model(
      input_ids=first_group.input_ids,
      seq_ids=first_group.seq_ids,
      input_pos=first_group.input_pos,
      cache_pos=first_group.cache_pos,
    )
  assert first_out.shape[1] == 256

  # Simulate Engine.step after the first chunk: no generated token because the
  # prompt tail is still unprocessed; cache_len becomes 256 and input_len=1.
  first_group.update(torch.tensor([prompt_ids[0]], dtype=torch.long), ['x'])
  assert chunk_seq.gen_tokens == []
  assert chunk_seq.cache_len == 256
  assert chunk_seq.input_len == 1

  # Scheduler.schedule() now reissues the remaining 256-token chunk.
  chunk_seq.input_len = 256
  chunk_last = last_logits(chunk_executor, chunk_seq)
  assert torch.allclose(full_last, chunk_last, atol=1e-3, rtol=1e-3)
  assert int(full_last.argmax()) == int(chunk_last.argmax())
