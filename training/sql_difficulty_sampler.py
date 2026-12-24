"""按四答执行反馈分层采题，始终将一个问题的四答交给同一张卡。"""
from random import Random


class DifficultySampler:
    def __init__(self, question_ids, initial_correct, steps, seed):
        self.question_ids = question_ids
        self.indices = {name: i for i, name in enumerate(question_ids)}
        self.estimates = [initial_correct[name] / 4 for name in question_ids]
        self.steps = steps
        self.seed = seed
        self.planned = []
        self.observed = 0
        self.rng = Random(seed)
        self.slots = []

    def next_indices(self):
        if self.observed != len(self.planned) or self.observed >= self.steps:
            raise ValueError('选题必须在上一组反馈完成后进行，并遵守更新预算')
        if not self.slots:
            self.slots = [0] * 2 + [1] * 7 + [2]
            self.rng.shuffle(self.slots)
        buckets = [[], [], []]
        for i, rate in enumerate(self.estimates):
            bucket = 0 if rate >= 0.875 else 2 if rate <= 0.125 else 1
            buckets[bucket].append(i)
        chosen = []
        for _ in range(2):
            desired = self.slots.pop()
            choices = buckets[desired] or buckets[1] or buckets[0] or buckets[2]
            index = self.rng.choice(choices)
            choices.remove(index)
            chosen.append(index)
        self.planned.append(tuple(self.question_ids[i] for i in chosen))
        return chosen

    def observe(self, groups):
        actual = tuple(name for name, _ in groups)
        if self.observed >= len(self.planned) or actual != self.planned[self.observed]:
            raise ValueError(f'双卡采样顺序错位：第 {self.observed + 1} 组，实际 {actual}')
        self.observed += 1
        for name, correct in groups:
            i = self.indices[name]
            self.estimates[i] = 0.5 * self.estimates[i] + 0.5 * correct / 4
