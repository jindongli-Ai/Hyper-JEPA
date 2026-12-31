"""Synthetic diagnostic for temporal order labels, not a JEPA training run.

Run python progress_pilot.py. No dependencies. State IDs are exact, deliberately
removing the hard perception problem. Train graphs see only recorded transitions.
The full graph is used for data generation and held-out scoring, never for votes.
"""
import csv
import sys
from collections import deque, Counter
from functools import lru_cache
from random import Random


def grid(seed, n=12):
    """Random spanning tree on a grid plus some additional bidirectional doors."""
    rng = Random(seed)
    edges = [(u, v) for u in range(n*n) for v in (u+1, u+n)
             if v < n*n and (v != u+1 or v % n)]
    rng.shuffle(edges)
    parent = list(range(n*n))
    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    neighbors = [set() for _ in parent]
    for u, v in edges:
        a, b = root(u), root(v)
        if a != b or rng.random() < 0.28:
            parent[a] = b
            neighbors[u].add(v)
            neighbors[v].add(u)
    return [tuple(sorted(x)) for x in neighbors]


def distance_to(predecessors):
    @lru_cache(None)
    def bfs(goal):
        d, q = {goal: 0}, deque([goal])
        while q:
            v = q.popleft()
            for u in predecessors[v]:
                if u not in d:
                    d[u] = d[v]+1
                    q.append(u)
        return d
    return bfs


def sign(x):
    return int(x > 0) - int(x < 0)


def run(seed, epsilon, paths_per_graph, tests=100):
    graph = grid(seed)
    truth = distance_to(graph)
    pairs = [(s, g) for g in range(len(graph)) for s, d in truth(g).items() if d == 10]
    def trajectory(rng):
        s, goal = rng.choice(pairs)
        path = [s]
        for _ in range(10):
            # Occasionally sample a uniformly random neighbor, including good ones.
            choices = graph[s]
            if rng.random() >= epsilon:
                choices = [u for u in choices if truth(goal)[u] < truth(goal)[s]]
            s = rng.choice(choices)
            path.append(s)
        return path

    experts = []
    for split in range(3):
        rng = Random(10000*seed+split)
        incoming = [set() for _ in graph]
        for _ in range(paths_per_graph):
            tr = trajectory(rng)
            for a, b in zip(tr, tr[1:]):
                incoming[b].add(a)
        experts.append(distance_to(incoming))

    stats = Counter()
    rng = Random(10000*seed+99)
    for _ in range(tests):
        tr = trajectory(rng)
        g = tr[-1]  # hindsight goal, possibly different from the behavior goal
        for t in range(len(tr)-3):
            a, b = tr[t], tr[t+2]
            stats["pairs"] += 1
            correct = sign(truth(g)[a] - truth(g)[b])
            stats["tie"] += int(correct == 0)
            stats["backward"] += int(correct == -1)
            stats["repeat"] += int(a == b)
            votes = []
            for model in experts:
                d = model(g)
                votes.append(sign(d[a]-d[b]) if a in d and b in d else 0)
            if votes[0] and len(set(votes)) == 1:
                stats["kept"] += 1
                stats["wrong"] += int(votes[0] != correct)
                stats["flip"] += int(votes[0] < 0)
                stats["old_wrong_kept"] += int(correct != 1)
    return stats


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["random_step_probability","train_paths_per_graph","pairs",
                     "time_ties_pct","time_backward_pct","time_not_strict_pct",
                     "same_id_pct","time_error_after_dropping_same_id_pct",
                     "kept_pct","time_error_on_kept_pct","vote_error_on_kept_pct","flips"])
    for eps in [0., .25, .5]:
        for size in [80, 240]:
            row = sum((run(i, eps, size) for i in range(12)), Counter())
            n, k = row["pairs"], row["kept"]
            assert n == 9600 and k > 0 and k <= n
            assert eps or not (row["tie"] + row["backward"])
            writer.writerow([eps, size, n, *[round(100*x/n, 2) for x in [
                row["tie"], row["backward"], row["tie"]+row["backward"],row["repeat"]]],
                round(100*(row["tie"]+row["backward"]-row["repeat"])/(n-row["repeat"]),2),
                round(100*k/n,2),
                round(100*row["old_wrong_kept"]/k, 2), round(100*row["wrong"]/k, 2),
                row["flip"]])


if __name__ == "__main__":
    main()
