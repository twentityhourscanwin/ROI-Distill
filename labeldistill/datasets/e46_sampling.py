"""Global frame schedules based on frozen teacher-matched object counts."""

import heapq
from operator import index
from random import Random

import numpy as np
from torch.utils.data import DistributedSampler


class _CoverageCycle:
    """Consume a random permutation completely before drawing another."""

    def __init__(self, size, rng):
        self.order = list(range(size))
        self.rng = rng
        self.cursor = size

    def take(self, count):
        result = []
        while len(result) < count:
            if self.cursor == len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            end = min(len(self.order), self.cursor + count - len(result))
            result.extend(self.order[self.cursor:end])
            self.cursor = end
        return result


def build_plan(counts, *, epochs, budget, seed):
    """Return original training-set row indices, shaped [epochs, global budget].

    A quarter of each epoch covers all frames in successive permutations.
    Other draws prioritize the least exposed eligible class, then the least
    visited eligible frame. All co-occurring matches contribute to exposure.
    Per-class heaps keep selection sublinear in the number of frames.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2 or 0 in counts.shape or counts.dtype.kind not in 'iu':
        raise ValueError('counts must be a nonempty 2-D matrix of integer object counts')
    if np.any(counts < 0):
        raise ValueError('negative teacher match count')
    epochs, budget = index(epochs), index(budget)
    size, num_classes = counts.shape
    if epochs < 1 or budget < 4 or budget % 4 or budget > 2 * size:
        raise ValueError('need epochs >= 1 and a multiple-of-four budget <= 2 * frames')

    # Python integers also avoid overflow when summing verified input counters.
    rows = counts.tolist()
    members = [np.flatnonzero(counts[:, k]).tolist() for k in range(num_classes)]
    rng = Random(index(seed))
    cycle = _CoverageCycle(size, rng)
    exposure = [0] * num_classes
    history = [0] * size
    plan = np.empty((epochs, budget), dtype=np.int64)

    for epoch in range(epochs):
        visits = [0] * size
        draws = cycle.take(budget // 4)

        def record(i):
            history[i] += 1
            visits[i] += 1
            for k, value in enumerate(rows[i]):
                exposure[k] += value

        for i in draws:
            record(i)
        # Ties among equally visited frames use seeded random priorities.
        # A heap can contain an old visit count when another class picked
        # that frame. The count can only go up, so refresh at the heap top.
        pools = []
        for frames in members:
            pool = [(history[i], rng.random(), i) for i in frames if visits[i] < 2]
            heapq.heapify(pool)
            pools.append(pool)

        while len(draws) < budget:
            active = [k for k, h in enumerate(pools) if h]
            if not active:
                raise ValueError(f'epoch {epoch}: insufficient matched frames under per-frame cap')
            lowest = min(exposure[k] for k in active)
            cls = rng.choice([k for k in active if exposure[k] == lowest])
            h = pools[cls]
            while h:
                seen, _, i = h[0]
                if visits[i] >= 2:
                    heapq.heappop(h)
                elif seen != history[i]:
                    heapq.heapreplace(h, (history[i], rng.random(), i))
                else:
                    record(i)
                    draws.append(i)
                    break
        rng.shuffle(draws)
        plan[epoch] = draws
    return plan


class E46Sampler(DistributedSampler):
    """Shard an identical, pre-shuffled global plan with no padding."""

    def __init__(self, plan, rank, num_replicas):
        self.plan = np.asarray(plan)
        if self.plan.ndim != 2 or 0 in self.plan.shape or self.plan.dtype.kind not in 'iu':
            raise ValueError('plan must be a nonempty 2-D matrix of integer frame indices')
        if (num_replicas <= 0 or self.plan.shape[1] % num_replicas
                or rank < 0 or rank >= num_replicas):
            raise ValueError('invalid rank or unequal per-rank budgets')
        super().__init__(range(self.plan.shape[1]), num_replicas=num_replicas,
                         rank=rank, shuffle=False, drop_last=False)

    def set_epoch(self, epoch):
        epoch = index(epoch)
        if epoch < 0 or epoch >= len(self.plan):
            raise ValueError(f'epoch {epoch} outside saved sampling plan')
        super().set_epoch(epoch)

    def __iter__(self):
        return iter(self.plan[self.epoch, self.rank::self.num_replicas].tolist())
