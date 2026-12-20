import threading
import time
import json
from pathlib import Path
import math
import torch
import psutil


def state_now():
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, OSError, psutil.Error):
        battery = None
    connected = any(v.isup and name not in ("lo", "lo0")
                    for name, v in psutil.net_if_stats().items())
    return torch.tensor([battery.percent / 100 if battery else 1.,
                         psutil.cpu_percent() / 100, psutil.virtual_memory().percent / 100,
                         float(connected)], dtype=torch.float32).clamp(0, 1)


class Monitor:

    def __init__(self, args, i):
        self.trace = []
        self.in_process = not getattr(args, "exchange", None)
        self.i = i
        self.metrics = getattr(args, "metrics", None)
        self.counter = 0
        self.watts = args.fed_watts
        self.sensor = args.power_mw
        if args.state_trace:
            with open(args.state_trace, encoding='utf8') as f:
                for line in f:
                    row = json.loads(line)
                    if int(row["device"]) != i:
                        continue
                    vals = [float(row[k]) for k in ("battery", "cpu", "memory", "network")]
                    if not all(0 <= v <= 1 for v in vals) or vals[-1] not in (0, 1):
                        raise ValueError("资源状态越界")
                    self.trace.append((torch.tensor(vals), row.get("watts")))
            if not self.trace:
                raise ValueError(f"设备 {i} 缺少资源轨迹")
        self.t = 0
        self.read()


    def read(self):
        if self.trace:
            self.state, self.sample = self.trace[min(self.t, len(self.trace)-1)]
        else:
            self.state, self.sample = state_now(), None

            if self.in_process:
                self.state[3] = 1.
        self.t += 1
        return self.state


    def power(self):
        if self.sensor:
            value = float(Path(self.sensor).read_text().strip())/1000
        else:
            value = float(self.sample if self.sample is not None else self.watts)
        if not math.isfinite(value) or value < 0:
            raise ValueError("功率读数无效")
        return value


def report(args, row):
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
    print(encoded, flush=True)
    if args.metrics:
        with args.metrics.open("a", encoding="utf8") as f:
            f.write(encoded+"\n")


class TestMeter:

    def __init__(self, args, mode):
        self.args, self.mode = args, mode or "FedMR"
        self.details = {}
        self.stop = threading.Event()
        self.proc = psutil.Process()
        self.peak = self.samples = self.joules = 0
        self.last = self.error = None
        self.cuda = torch.cuda.is_available()


    def sample(self):
        watts = (float(self.args.power_mw.read_text().strip())/1000
                 if self.args.power_mw else self.args.fed_watts)
        if not math.isfinite(watts) or watts < 0:
            raise ValueError("无效功率")
        now = time.perf_counter()
        if self.last:
            t, w = self.last
            self.joules += (w+watts)*.5*(now-t)
        self.last = now, watts
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.samples += 1


    def poll(self):
        try:
            while not self.stop.wait(self.args.sample_ms/1000):
                self.sample()
        except Exception as exc:
            self.error = exc


    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.sample()
        self.start = self.last[0]
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.worker.start()
        return self


    def __exit__(self, kind, exc, tb):
        self.stop.set()
        self.worker.join()
        if kind:
            return
        if self.error:
            raise self.error
        if self.cuda:
            torch.cuda.synchronize()
        self.sample()
        report(self.args, dict(stage="test", mode=self.mode, device=self.args.edge_id,
              seconds=self.last[0]-self.start, **self.details, samples=self.samples, energy_j=self.joules,
              power_source="sensor" if self.args.power_mw else "fixed_estimate",
              sampled_peak_rss_mib=self.peak/2**20,
              cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if self.cuda else None))
