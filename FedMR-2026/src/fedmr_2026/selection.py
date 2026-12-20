import time
import numpy as np
import math
import random
import torch
from sklearn.neighbors import NearestNeighbors
import heapq
from .config import CONFIG, ETA_Q, K, MU, TEMP, Z
from .state import state_now
from .models import Action, Controller, fit_mse, mlp
from .feedback import features, feedback
from .reward import cost
from .inference import knn


class Edge:

    def __init__(self, units, valid, cap, budget, alpha=.5):
        self.maximum = CONFIG["max_memory_units"]
        units = units[-self.maximum:]
        self.units, self.valid = units, valid
        self.cap, self.budget, self.alpha = cap, budget, alpha
        self.scorer, self.traffic = None, 0
        self.pending = []
        self.policy = Controller()
        self.active = set()
        self.keys = np.stack([u.key for u in units])
        self.labels = np.array([u.target_id for u in units])
        self.native = np.array([u.native for u in units])
        self.energy = np.array([u.energy_cost for u in units])
        self.privacy = np.array([u.privacy_score for u in units])
        self.predictor = mlp(self.keys.shape[1]+5+4+4, False)
        self.gain_mean, self.gain_scale = 0., 1.
        self.refresh()


    @torch.no_grad()
    def refresh(self):
        self.x, y = features(self.units)
        model = self.scorer
        self.score = ((1-MU)*y+MU*model(self.x) if model is not None else y).numpy()


    def predict(self, subset, queries, labels, native):
        ids = np.fromiter(subset, dtype=int)
        if not len(ids):
            return native.copy(), np.empty((len(native), 0), int)
        p, near = knn(self.keys[ids], self.labels[ids], queries, labels)
        return (1-self.alpha)*native+self.alpha*p, ids[near]


    def gains(self, subset, candidates, a):
        ids = np.array(candidates, dtype=int)
        p, _ = self.predict(subset, self.keys[ids], self.labels[ids], self.native[ids])

        return (np.log1p(self.x[ids, -5].numpy()/np.maximum(p, 1e-300))
                - a.le*self.energy[ids] - a.lp*self.privacy[ids])


    def window(self, subset, probes, update=False, details=False):
        q = np.stack([u.key for u in probes])
        y = np.array([u.target_id for u in probes])
        p = np.array([u.native for u in probes])
        start = time.perf_counter()
        final, near = self.predict(subset, q, y, p)
        elapsed = time.perf_counter()-start
        if update:
            for row, gain in zip(near, final-p):
                feedback(self.units, row, gain)
        ppl = lambda values: math.exp(-np.log(np.maximum(values, 1e-300)).mean())
        if details:
            return ppl(p)-ppl(final), elapsed, near, final-p
        return ppl(p)-ppl(final), elapsed


    def gain_input(self, i, state, n, e, p, score):
        stats = [n/self.cap, e/max(n, 1), p/max(n, 1), score/max(n, 1)]
        return torch.cat((self.x[i], state, torch.tensor(stats, dtype=torch.float32)))


    def train_predictor(self):
        xs, ys = [], []
        pool = list(range(len(self.units)))
        for _ in range(96):
            i = random.choice(pool)
            s = set(random.sample(pool, random.randint(0, min(len(pool), self.cap, 128))))
            s.discard(i)
            probes = random.sample(self.valid, min(16, len(self.valid)))
            xs.append(self.gain_input(i, self.monitor.state if hasattr(self,"monitor") else state_now(), len(s), self.energy[list(s)].sum(),
                                      self.privacy[list(s)].sum(), self.score[list(s)].sum()))
            before = self.window(s, probes)[0]
            after = self.window(s | {i}, probes)[0]
            ys.append(ETA_Q*(after-before)/100)

        self.gain_mean, self.gain_scale = float(np.mean(ys)), max(1e-8, float(np.std(ys)))
        y = (torch.tensor(ys, dtype=torch.float32)-self.gain_mean)/self.gain_scale
        fit_mse(self.predictor, torch.stack(xs), y, 30)


    @torch.no_grad()
    def select(self, a, state, arrivals):
        self.refresh()
        traffic, self.traffic = self.traffic, 0
        work = 0
        limit = min(a.limit, self.cap)
        if cost(0, 0, 0, 0, traffic) > self.budget:
            raise ValueError("通信成本已超过总预算，当前动作不可行")


        def totals(s):
            idx = list(s)
            return self.energy[idx].sum(), self.privacy[idx].sum(), self.score[idx].sum()


        def feasible(n, e, p, effort):
            return effort <= a.work and cost(effort, n, e, p, traffic) <= self.budget


        def extend(s, ranked, count, effort):
            e, p, _ = totals(s)
            for i in ranked:
                if count <= 0 or len(s) >= limit:
                    break
                if i not in s and feasible(len(s)+1, e+self.energy[i], p+self.privacy[i], effort):
                    s.add(i)
                    e += self.energy[i]
                    p += self.privacy[i]
                    count -= 1



        def best(ids, values, n):
            ids = np.asarray(list(ids), dtype=int)
            if n<=0 or not len(ids):
                return []
            if n>=len(ids):
                return ids
            return ids[np.argpartition(-np.asarray(values), n-1)[:n]]

        self.iterations = 0
        s = set()

        if a.mode == 'offline':
            pool = set(arrivals) | self.active
            extend(s, sorted(pool, key=self.score.take, reverse=True), 1, 1)
            work = int(bool(s))

            while self.iterations < Z and s and len(s) < limit and pool-s and work < a.work:
                self.iterations += 1

                remaining = list(pool-s)
                blocks = max(1, len(pool)//len(s))
                e, p, _ = totals(s)
                width = min(limit, len(remaining))
                room = min(a.work-work, blocks*width)
                lo, hi = 0, room

                while lo < hi:
                    mid = (lo+hi+1)//2
                    if feasible(len(s), e, p, work+mid):
                        lo = mid
                    else:
                        hi = mid-1
                if not lo:
                    break
                candidates = {}
                for offset in range(0, lo, width):
                    draw = random.sample(remaining, min(width, lo-offset))
                    gains = self.gains(s, draw, a)
                    work += len(draw)
                    candidates.update(zip(draw, gains))
                old = len(s)
                extend(s, sorted(candidates, key=candidates.get, reverse=True),
                       max(1, limit//Z), work)
                if len(s) == old:
                    break

        elif a.mode == 'online-batch':
            buffer = list(dict.fromkeys(i for i in arrivals if i not in self.active))
            n = min(len(buffer), a.work//5)
            while n and not feasible(0, 0, 0, 5*n):
                n //= 2
            work = 5*n
            active = list(self.active)
            extend(s, best(active, self.score[active], limit), limit, work)
            if n:
                r = buffer[:n]

                values = self.gains(s, r, a)
                previous = list(s)
                options = []
                for ratio in (.2, .4, .6, .8, 1.):
                    candidate = set()
                    take = math.ceil(ratio*min(limit, n))
                    extend(candidate, best(r, values, take), take, work)
                    extend(candidate, best(previous, self.score[previous], limit-len(candidate)), limit, work)
                    options.append(candidate)
                s = max(options, key=lambda c: self.score[list(c)].sum())

        elif a.mode == 'online-immediate':

            active = list(self.active)
            extend(s, best(active, self.score[active], limit), limit, 0)
            e, p, score = totals(s)
            heap = [(self.score[i], i) for i in s]
            heapq.heapify(heap)
            for i in arrivals:
                if i in s:
                    continue
                if not feasible(len(s), e, p, work+1):
                    break
                x = self.gain_input(i, state, len(s), e, p, score)
                gain = self.gain_mean+self.gain_scale*self.predictor(x[None]).item()
                j = heap[0][1] if len(s) >= limit else None
                ne = e+self.energy[i]-(self.energy[j] if j is not None else 0.)
                npv = p+self.privacy[i]-(self.privacy[j] if j is not None else 0.)
                extra = (cost(work+1, min(limit,len(s)+1), ne, npv, traffic)
                         - cost(work, len(s), e, p, traffic))
                work += 1

                if gain <= extra or (j is not None and self.score[i] <= self.score[j]):
                    continue
                if feasible(min(limit, len(s)+1), ne, npv, work):
                    if j is not None:
                        heapq.heappop(heap)
                        s.remove(j)
                        score -= self.score[j]
                    heapq.heappush(heap, (self.score[i], i))
                    s.add(i)
                    score += self.score[i]
                    e, p = ne, npv
        else:
            raise ValueError(a.mode)
        e, p, _ = totals(s)
        self.last_cost = cost(work, len(s), e, p, traffic)
        self.last_work = work
        if len(s)>limit or not feasible(len(s), e, p, work):
            raise RuntimeError("FedMR infeasible action")
        self.active = s
        return s


    def observe(self, group):

        if self.active:
            self.window(self.active, group, update=True)
        return self.append(group)


    def append(self, group):
        if not group:
            return

        drop = max(0, len(self.units)+len(group)-self.maximum)
        self.units = (self.units+group)[-self.maximum:]
        self.active = {i-drop for i in self.active if i>=drop}
        self.pending = [i-drop for i in self.pending if i>=drop]
        self.search = None
        self.index = np.empty(0, dtype=int)
        self.keys = np.stack([u.key for u in self.units])
        self.labels = np.array([u.target_id for u in self.units])
        self.native = np.array([u.native for u in self.units])
        self.energy = np.array([u.energy_cost for u in self.units])
        self.privacy = np.array([u.privacy_score for u in self.units])
        return max(0, len(self.units)-len(group))


    def apply_action(self, a, state, order, arrived):
        stream = list(dict.fromkeys(i for i in [*self.pending, *arrived] if i not in self.active))
        self.select(a, state, order if a.mode == "offline" else stream)
        if a.mode == "online-batch":
            self.pending = stream[self.last_work//5:]
        elif a.mode == "online-immediate":
            self.pending = stream[self.last_work:]
        else:
            self.pending.clear()


    @torch.no_grad()
    def deploy(self, fixed=None, available=None, start=0):
        state = self.monitor.read() if hasattr(self, "monitor") else state_now()
        order = list(range(len(self.units))) if available is None else list(available)
        work = max(10, 10*len(order))
        if fixed:
            penalty = .4 if fixed=='online-batch' else .5
            a = Action(fixed, penalty, penalty, self.cap, work)
        else:
            a = self.policy.decide(state, self.cap, work)
        self.apply_action(a, state, order, order[start:])
        self.build_index(self.active)
        print(f"[FedMR] {a.mode} L={a.limit} active={len(self.index)} "
              f"work={self.last_work}/{a.work} cost={self.last_cost:.5f}/{self.budget}")


    def build_index(self, ids):
        self.active = set(ids)
        self.index = np.fromiter(self.active, dtype=int)
        self.search = None
        if len(self.index):
            self.search = NearestNeighbors(n_neighbors=min(K, len(self.index)),
                                           metric='euclidean', algorithm='brute', n_jobs=1)
            self.search.fit(self.keys[self.index])


    def infer(self, query, target, native, update=True):
        if self.search is None:
            return native
        d, idx = self.search.kneighbors(query.reshape(1, -1))
        near = self.index[idx[0]]
        weights = np.exp((d[0].min()-d[0].astype(float))/TEMP)
        prob = weights[self.labels[near]==target].sum()/weights.sum()
        final = (1-self.alpha)*native+self.alpha*prob
        if update:
            feedback(self.units, near, final-native)
        return final
