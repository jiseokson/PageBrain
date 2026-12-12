from types import SimpleNamespace

import pytest
import torch

from pagebrain.block import BlockManager
from pagebrain.cache import CacheManager


@pytest.fixture
def cache_system():
  config = SimpleNamespace(
    num_blocks=8,
    num_layers=2,
    num_heads=1,
    d_head=2,
    page_size=4,
    device='cpu',
    dtype=torch.float32,
  )
  block_manager = BlockManager(config)
  cache_manager = CacheManager(block_manager, config)
  return block_manager, cache_manager


def get_allocated_blocks(cache_manager, layer_idx):
  return [
    block_id
    for (_, table_layer_idx), block_ids in cache_manager.block_table.items()
    if table_layer_idx == layer_idx
    for block_id in block_ids
  ]


def update_cache(cache_manager, seq_ids, layer_idx, positions):
  block_manager = cache_manager.block_manager
  max_input_len = max(length for _, length in positions)
  shape = (
    len(seq_ids),
    block_manager.num_heads,
    max_input_len,
    block_manager.d_head,
  )
  keys = torch.zeros(shape, device=block_manager.device, dtype=block_manager.dtype)
  values = torch.zeros_like(keys)
  input_pos = torch.tensor(positions, device=block_manager.device, dtype=torch.long)

  cache_manager.update(seq_ids, layer_idx, keys, values, input_pos)


def assert_block_conservation(block_manager, cache_manager):
  for layer_idx in range(block_manager.num_layers):
    free_count = len(block_manager.free_list[layer_idx])
    allocated_count = len(get_allocated_blocks(cache_manager, layer_idx))
    assert free_count + allocated_count == block_manager.num_blocks


def snapshot_block_table(cache_manager):
  return {
    key: block_ids.copy()
    for key, block_ids in cache_manager.block_table.items()
  }


def test_block_conservation_after_allocation(cache_system):
  block_manager, cache_manager = cache_system
  assert_block_conservation(block_manager, cache_manager)

  update_cache(cache_manager, ['seq-a', 'seq-b'], 0, [(0, 5), (0, 4)])
  update_cache(cache_manager, ['seq-a', 'seq-c'], 1, [(0, 1), (0, 8)])
  assert_block_conservation(block_manager, cache_manager)

  cache_manager.free(['seq-a'])
  assert_block_conservation(block_manager, cache_manager)

  cache_manager.free(['seq-b', 'seq-c'])
  assert_block_conservation(block_manager, cache_manager)


def test_blocks_have_unique_owners_per_layer(cache_system):
  _, cache_manager = cache_system
  layer_idx = 0
  seq_ids = ['seq-a', 'seq-b', 'seq-c']
  update_cache(cache_manager, seq_ids, layer_idx, [(0, 5), (0, 4), (0, 8)])

  ownership = [
    set(cache_manager.block_table[(seq_id, layer_idx)])
    for seq_id in seq_ids
  ]
  for owner_idx, owner_blocks in enumerate(ownership):
    for other_blocks in ownership[owner_idx + 1:]:
      assert owner_blocks.isdisjoint(other_blocks)

  allocated = get_allocated_blocks(cache_manager, layer_idx)
  assert len(allocated) == len(set(allocated))


def test_allocates_new_block_only_after_boundary(cache_system):
  block_manager, cache_manager = cache_system
  seq_id = 'seq-a'
  layer_idx = 0
  initial_free_count = len(block_manager.free_list[layer_idx])
  updates = [
    ((0, 1), 1),
    ((1, 2), 1),
    ((3, 1), 1),
    ((4, 1), 2),
    ((5, 3), 2),
    ((8, 1), 3),
  ]

  for position, expected_blocks in updates:
    update_cache(cache_manager, [seq_id], layer_idx, [position])
    allocated_count = len(cache_manager.block_table[(seq_id, layer_idx)])
    free_count = len(block_manager.free_list[layer_idx])

    assert allocated_count == expected_blocks
    assert initial_free_count - free_count == expected_blocks


def test_release_returns_all_blocks(cache_system):
  block_manager, cache_manager = cache_system
  initial_free_blocks = [
    set(free_blocks)
    for free_blocks in block_manager.free_list
  ]

  update_cache(cache_manager, ['seq-a', 'seq-b'], 0, [(0, 5), (0, 4)])
  update_cache(cache_manager, ['seq-a', 'seq-b'], 1, [(0, 8), (0, 1)])
  seq_a_blocks = [
    set(cache_manager.block_table[('seq-a', layer_idx)])
    for layer_idx in range(block_manager.num_layers)
  ]
  seq_b_blocks = [
    set(cache_manager.block_table[('seq-b', layer_idx)])
    for layer_idx in range(block_manager.num_layers)
  ]

  cache_manager.free(['seq-a'])
  for layer_idx in range(block_manager.num_layers):
    free_blocks = set(block_manager.free_list[layer_idx])
    assert ('seq-a', layer_idx) not in cache_manager.block_table
    assert seq_a_blocks[layer_idx] <= free_blocks
    assert seq_b_blocks[layer_idx].isdisjoint(free_blocks)

  cache_manager.free(['seq-b'])
  for layer_idx in range(block_manager.num_layers):
    assert ('seq-b', layer_idx) not in cache_manager.block_table
    assert set(block_manager.free_list[layer_idx]) == initial_free_blocks[layer_idx]


def test_block_table_entries_are_valid_physical_indices(cache_system):
  block_manager, cache_manager = cache_system
  update_cache(cache_manager, ['seq-a', 'seq-b'], 0, [(0, 5), (0, 4)])
  update_cache(cache_manager, ['seq-a', 'seq-c'], 1, [(0, 8), (0, 5)])

  for (_, layer_idx), block_ids in cache_manager.block_table.items():
    free_blocks = set(block_manager.free_list[layer_idx])
    for block_id in block_ids:
      assert isinstance(block_id, int)
      assert 0 <= block_id < block_manager.num_blocks
      assert block_id not in free_blocks
      assert block_id < block_manager.gpu_k_pool[layer_idx].size(0)
      assert block_id < block_manager.gpu_v_pool[layer_idx].size(0)


def test_allocation_failure_preserves_free_list(cache_system):
  block_manager, _ = cache_system
  layer_idx = 0
  free_before = block_manager.free_list[layer_idx].copy()

  with pytest.raises(RuntimeError, match='not enough free blocks'):
    block_manager.alloc(layer_idx, block_manager.num_blocks + 1)

  assert block_manager.free_list[layer_idx] == free_before


def test_cache_update_failure_preserves_allocator_and_mapping(cache_system):
  block_manager, cache_manager = cache_system
  layer_idx = 0
  update_cache(cache_manager, ['existing-seq'], layer_idx, [(0, 8)])
  free_before = block_manager.free_list[layer_idx].copy()
  table_before = snapshot_block_table(cache_manager)

  with pytest.raises(RuntimeError, match='not enough free blocks'):
    update_cache(
      cache_manager,
      ['seq-a', 'seq-b'],
      layer_idx,
      [(0, 16), (0, 16)],
    )

  assert block_manager.free_list[layer_idx] == free_before
  assert snapshot_block_table(cache_manager) == table_before
