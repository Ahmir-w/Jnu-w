import time
import numpy as np
import json
import math
import random
import psutil
from .config import ETA_Q
from .feedback import feedback


def cost(work, n, energy, sensitivity, traffic):
    return (.002*work/1000 + .15*n/100 + .2*energy/1000
            + 2*sensitivity/max(n, 1) + .1*traffic/2**20)


class Episode:

    def __init__(self, c, delay):
        self.c, self.delay = c, delay
        self.events = {}
        self.record = {}
        self.rewards, self.costs = {}, {}
        self.queued = []


    def release(self, tick):
        while self.queued and self.queued[0][0] <= tick:
            _, event, improvement, near, gains = self.queued.pop(0)
            for ids, gain in zip(near, gains):
                feedback(ids, range(len(ids)), gain)
            latency, energy, memory, spent = self.events.pop(event)
            self.rewards[event] = (ETA_Q*improvement/100 - .1*latency/.01
                                   - .2*energy/10 - .002*memory - .02*spent)
            self.costs[event] = spent
            monitor = self.c.monitor
            if monitor.metrics:
                row = self.record.pop(event)
                row.update(stage="train", device=monitor.i, delta_ppl=float(improvement),
                           reward=float(self.rewards[event]), cost=float(spent),
                           retrieval_seconds=float(latency), energy_j=float(energy),
                           active_mib=float(memory))
                with monitor.metrics.open("a", encoding="utf8") as out:
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")


    def step(self, t, arrived, visible=None):
        c = self.c
        self.release(t)
        state = c.monitor.read()
        start_power = c.monitor.power()
        started = time.perf_counter()
        order = list(range(len(c.units))) if visible is None else visible
        action = c.policy.decide(state, c.cap, max(10, 10*len(order)), t)
        traffic = c.traffic
        c.apply_action(action, state, order, arrived)
        filter_sec = time.perf_counter()-started
        probes = random.sample(c.valid, min(32, len(c.valid)))
        improvement, elapsed, near, gains = c.window(c.active, probes, details=True)
        duration = time.perf_counter()-started
        energy = .5*(start_power+c.monitor.power())*duration
        ids = np.array(sorted(c.active), dtype=int)

        memory = (ids.nbytes + len(ids)*(c.keys.strides[0]+c.labels.itemsize))/2**20
        if c.monitor.metrics:
            c.monitor.counter += 1
            source = "sensor" if c.monitor.sensor else ("trace" if c.monitor.sample is not None else "fixed")
            self.record[t] = dict(action_id=c.monitor.counter, feedback_delay=self.delay,
                                  state=state.tolist(), action=action._asdict(), active=len(ids),
                                  filter_seconds=filter_sec, model_payload_bytes=traffic,
                                  rss_mib=psutil.Process().memory_info().rss/2**20,
                                  power_source=source, work=c.last_work, offline_iterations=c.iterations)
        self.events[t] = (elapsed/len(probes), energy, memory, c.last_cost)

        refs = [[c.units[j] for j in row] for row in near]
        self.queued.append((t+self.delay, t, improvement, refs, gains))
        self.release(t)


    def finish(self):
        self.release(math.inf)
        if self.events or set(self.rewards) != set(self.c.policy.history):
            raise RuntimeError("奖励与历史动作不匹配")
        self.c.policy.learn(self.rewards, self.costs, self.c.budget)
        return np.mean(list(self.rewards.values()))
