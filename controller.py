"""Draft-length controllers: before every pass of the speculative decoder, pick k (tokens to draft).

The decoder (spec_decode.SpecDecoder.generate(controller=...)) calls, per generation and per pass:

    controller.reset(batch, lengths)       # a new batch: its size and the tokens each row will generate
    k = controller.choose(step, batch, ctx)  # before a pass: drafted tokens for the whole batch (0 = plain step);
                                             # ctx = KV columns the pass will read (None: unknown, use the table)
    controller.observe(k, hist)            # after a pass: hist[a] = number of running rows that accepted a drafts

hist arrives inside the decoder's one existing GPU->CPU synchronisation per pass, so a controller adds no
synchronisation of its own. This module is pure Python (no torch): sim_controller.py replays acceptance traces
through exactly the same objects offline.

  FixedK          the same k every pass (k = 0: plain decoding)
  Lookup          a k chosen offline for each batch size (and, optionally, prompt group)
  AcceptanceOnly  k = ceil(EMA of accepted drafts) + 1: follows acceptance, ignores what a pass costs
                  (an acceptance-driven rule in the spirit of adaptive speculation in serving systems)
  Adaptive        ours: estimated tokens per pass from live acceptance, divided by the measured cost of a pass
                  T(B, k); conservative (lower confidence bound on acceptance, slow to add heads, quick to drop
                  them, one step at a time) with occasional probing of one more head. adaptive_ctx: the same, with
                  the cost of a pass also depending on the context it reads, T(B, k, L) (step 7)
"""
import bisect
import csv
import math
import time


def _interp(table, B):
    """table {batch: value}: linear in log(batch size) between measured sizes, constant outside them."""
    bs = sorted(table)
    if B <= bs[0]:
        return table[bs[0]]
    if B >= bs[-1]:
        return table[bs[-1]]
    i = bisect.bisect_left(bs, B)
    if bs[i] == B:
        return table[B]
    lo, hi = bs[i - 1], bs[i]
    w = (math.log(B) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (1 - w) * table[lo] + w * table[hi]


class CostModel:
    """Measured time of one decoder pass T(B, k) (hpc_bench.py cost_table.csv, column full_pass_ms).

    A plain pass (k = 0) is cheapest while every row of the batch has the same length: no mask, plain slice
    writes, no synchronisation. After the first speculative pass of a batch with several rows, rows differ in
    length and a plain pass needs the per-row path; `diverged` holds that measured cost per batch size
    (sim_controller.py measures it). Without it, the cost of a k=1 pass minus its draft heads is used."""

    def __init__(self, table, diverged=None, draft=None, ctx_rows=None, ref_ctx=512):
        """ctx_rows: [(batch, k, context, ms)] measured at several context lengths (hpc_bench.py part B with
        --context). Per (batch, k) a least-squares line T = a + s * L, as the KV term B * L * kappa of the
        traffic model predicts; ms(..., ctx=L) then reads that line. Without ctx_rows, or with ctx=None, the
        cost is the table at ref_ctx, exactly as before."""
        self.ref_ctx = int(ref_ctx)
        self.line = {}
        pts = {}
        for b, k, L, v in (ctx_rows or []):
            pts.setdefault((int(b), int(k)), []).append((float(L), float(v)))
        for key, xy in pts.items():
            if len({x for x, _ in xy}) >= 2:
                n = len(xy)
                mx, my = sum(x for x, _ in xy) / n, sum(y for _, y in xy) / n
                sxx = sum((x - mx) ** 2 for x, _ in xy)
                slope = sum((x - mx) * (y - my) for x, y in xy) / sxx
                self.line[key] = (my - slope * mx, max(slope, 0.0))  # a, s (time never falls with context)
        self.t = {(int(b), int(k)): float(v) for (b, k), v in table.items()}
        self.batches = sorted({b for b, _ in self.t})
        self.ks = sorted({k for _, k in self.t})
        draft = draft or {}
        if diverged:
            self.div = {int(b): float(v) for b, v in diverged.items()}
        else:  # conservative estimate: a k=1 pass without drafting
            self.div = {b: self.t[(b, min(1, self.ks[-1]))] - float(draft.get(b, 0.0)) for b in self.batches}
        self.div = {b: max(v, self.t[(b, 0)]) for b, v in self.div.items()}
        self._memo = {}

    @classmethod
    def from_csv(cls, path, column="full_pass_ms", diverged=None):
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        draft = {int(r["batch"]): float(r.get("draft_ms") or 0) for r in rows if int(r["k"]) == 1}
        return cls({(r["batch"], r["k"]): r[column] for r in rows}, diverged, draft)

    @classmethod
    def from_csvs(cls, paths, column="full_pass_ms", diverged=None, ref_ctx=512):
        """Several cost tables, one per context length (their `context` column). The table at ref_ctx is the
        context-blind model; all of them together give the per-(batch, k) lines in context."""
        if isinstance(paths, str):
            paths = [paths]
        tables = []
        for p in paths:
            with open(p) as fh:
                tables.append(list(csv.DictReader(fh)))
        ref = next((t for t in tables if t and int(t[0].get("context", ref_ctx)) == ref_ctx), tables[0])
        draft = {int(r["batch"]): float(r.get("draft_ms") or 0) for r in ref if int(r["k"]) == 1}
        ctx_rows = [(r["batch"], r["k"], r.get("context", ref_ctx), r[column]) for t in tables for r in t]
        return cls({(r["batch"], r["k"]): r[column] for r in ref}, diverged, draft, ctx_rows,
                   int(ref[0].get("context", ref_ctx)))

    def has_context(self):
        return bool(self.line)

    def _at(self, b, k, L):
        """ms of a (b, k) pass at context L: the measured line, or the table if (b, k) has no line."""
        line = self.line.get((b, k))
        if line is None:
            return self.t[(b, k)]
        return line[0] + line[1] * L

    def ms(self, B, k, diverged=False, ctx=None):
        L = None if (ctx is None or not self.line) else 32 * (min(max(int(ctx), 32), 8192) // 32)  # 32-token steps
        key = (B, k, bool(diverged and k == 0 and B > 1), L)
        v = self._memo.get(key)
        if v is None:
            kk = min(k, self.ks[-1])
            if L is None:
                v = _interp(self.div, B) if key[2] else _interp({b: self.t[(b, kk)] for b in self.batches}, B)
            elif key[2]:  # plain pass on the per-row path: measured at ref_ctx, shifted by the plain pass's slope
                # (self.div may cover only some batch sizes, e.g. the ones in controller_config.json)
                shifted = {b: self.div[b] + self._at(b, 0, L) - self._at(b, 0, self.ref_ctx)
                           for b in self.div if (b, 0) in self.t}
                v = _interp(shifted or self.div, B)
            else:
                v = _interp({b: self._at(b, kk, L) for b in self.batches}, B)
            self._memo[key] = v
        return v

    def break_even(self, B, k):
        return self.ms(B, k) / self.ms(B, 0)


class Controller:
    name = "controller"
    max_k = 0

    def __init__(self):
        self.overhead_s = 0.0   # CPU time spent inside choose() and observe()
        self.decisions = 0
        self.history = []       # k of every pass

    def reset(self, batch, lengths):
        self.history = []

    def choose(self, step, batch, ctx=None):
        raise NotImplementedError

    def observe(self, k, hist):
        pass

    def overhead_us(self):
        return 1e6 * self.overhead_s / max(self.decisions, 1)


class FixedK(Controller):
    def __init__(self, k):
        super().__init__()
        self.k = self.max_k = int(k)
        self.name = f"fixed_{k}"

    def choose(self, step, batch, ctx=None):
        self.decisions += 1
        self.history.append(self.k)
        return self.k


class Lookup(Controller):
    """k from a table {batch size: k}, the nearest measured batch size (in log scale) when not in the table."""

    def __init__(self, table, name="lookup", max_k=4):
        super().__init__()
        self.table = {int(b): int(k) for b, k in table.items()}
        self.name, self.max_k = name, max(max_k, max(self.table.values()))

    def choose(self, step, batch, ctx=None):
        t = time.perf_counter()
        b = min(self.table, key=lambda x: abs(math.log(x) - math.log(max(batch, 1))))
        k = self.table[b]
        self.overhead_s += time.perf_counter() - t
        self.decisions += 1
        self.history.append(k)
        return k


class AcceptanceOnly(Controller):
    """k = ceil(EMA of accepted drafts per pass) + 1, between 1 and max_k. Never turns speculation off and never
    looks at what a pass costs: the baseline that shows why cost awareness matters at large batch."""

    name = "accept_only"

    def __init__(self, max_k=4, beta=0.8, k_init=2):
        super().__init__()
        self.max_k, self.beta, self.k_init = max_k, beta, k_init

    def reset(self, batch, lengths):
        super().reset(batch, lengths)
        self.ema = None

    def choose(self, step, batch, ctx=None):
        t = time.perf_counter()
        k = self.k_init if self.ema is None else min(self.max_k, max(1, math.ceil(self.ema) + 1))
        self.overhead_s += time.perf_counter() - t
        self.decisions += 1
        self.history.append(k)
        return k

    def observe(self, k, hist):
        if not hist or k == 0:
            return
        t = time.perf_counter()
        n = sum(hist)
        if n:
            mean = sum(a * c for a, c in enumerate(hist)) / n
            self.ema = mean if self.ema is None else self.beta * self.ema + (1 - self.beta) * mean
        self.overhead_s += time.perf_counter() - t


class Adaptive(Controller):
    """Throughput-maximising, conservative draft-length controller.

    For each head j it keeps (decayed) counts of attempts and successes, where an attempt is a running row whose
    heads 1..j-1 were all accepted. The conditional acceptance a_j is estimated from these counts plus a prior
    (prior_alpha[j], worth prior_strength pseudo-observations), and lowered by z standard errors. Expected tokens
    per pass with k drafts is 1 + sum_{j<=k} prod_{i<=j} a_i; the controller wants the k with the most expected
    tokens per millisecond, E[tokens/pass](k) / T(B, k), using the measured cost model.
    It moves one step at a time: up only when that gains more than `margin`, down as soon as down is better.
    Every `probe_every` passes it drafts one head more than its current k for one pass, so heads it does not use
    keep being measured (0 = never probe) - but only once the batch has diverged (or at batch 1): the first
    speculative pass of a multi-row batch makes every later plain pass take the slower per-row path, so it never
    leaves the cheap plain path just to explore. The first k comes from the prior and the cost model alone."""

    name = "adaptive"

    def __init__(self, cost, max_k=4, z=1.0, margin=0.03, probe_every=16, decay=0.97, k_init=None,
                 prior_alpha=(0.5, 0.45, 0.4, 0.35), prior_strength=4.0, probe_off=0, use_ctx=False):
        super().__init__()
        self.cost, self.max_k = cost, max_k
        # use_ctx: price a pass at the context it reads, T(B, k, L) (adaptive_ctx, step 7); False: the table at the
        # reference context, as in steps 4-5
        self.use_ctx = bool(use_ctx)
        if self.use_ctx:
            self.name = "adaptive_ctx"
        self.z, self.margin, self.probe_every, self.decay, self.k_init = z, margin, probe_every, decay, k_init
        # while the heads are off (k = 0), one step with one head every probe_off steps (0 = never): with the heads
        # off nothing is measured, so a low early estimate would otherwise keep them off for good (step 5b)
        self.probe_off = int(probe_off)
        self.prior = [float(prior_alpha[min(j, len(prior_alpha) - 1)]) for j in range(max_k)]
        self.m = prior_strength

    def config(self):
        return dict(z=self.z, margin=self.margin, probe_every=self.probe_every, decay=self.decay, k_init=self.k_init,
                    prior_alpha=self.prior, prior_strength=self.m, max_k=self.max_k, probe_off=self.probe_off,
                    use_ctx=self.use_ctx)

    def reset(self, batch, lengths):
        super().reset(batch, lengths)
        self.s = [0.0] * self.max_k
        self.n = [0.0] * self.max_k
        self.diverged = False
        self.since_probe = 0
        self.since_off = 0
        self.probes = 0
        # first pass: the best k under the prior alone (k_init caps it), so a batch where speculation cannot pay
        # starts, and stays, on the cheap plain path
        sc = self.scores(batch)
        self.k = max(range(len(sc)), key=lambda k: sc[k])
        if self.k_init is not None:
            self.k = min(self.k, self.k_init)

    def acceptance(self, j):
        """Lower confidence bound on head j's conditional acceptance (0-based j)."""
        n = self.n[j] + self.m
        p = (self.s[j] + self.prior[j] * self.m) / n
        return max(0.0, p - self.z * math.sqrt(p * (1 - p) / (n + 1)))

    def expected_tpp(self, k):
        tpp, chain = 1.0, 1.0
        for j in range(k):
            chain *= self.acceptance(j)
            tpp += chain
        return tpp

    def scores(self, batch, ctx=None):
        """Expected tokens per millisecond for k = 0..max_k (at context ctx when use_ctx)."""
        out, tpp, chain = [], 1.0, 1.0
        L = ctx if self.use_ctx else None
        for k in range(self.max_k + 1):
            if k:
                chain *= self.acceptance(k - 1)
                tpp += chain
            out.append(tpp / self.cost.ms(batch, k, self.diverged, L))
        return out

    def choose(self, step, batch, ctx=None):
        t = time.perf_counter()
        sc = self.scores(batch, ctx)
        best = max(range(len(sc)), key=lambda k: sc[k])
        if best > self.k and sc[self.k + 1] > sc[self.k] * (1 + self.margin):
            self.k += 1
        elif best < self.k and sc[self.k - 1] > sc[self.k]:
            self.k -= 1
        k = self.k
        self.since_probe += 1
        if (self.probe_every and self.since_probe >= self.probe_every and self.k < self.max_k
                and (self.diverged or batch == 1)):
            k, self.since_probe = self.k + 1, 0  # one pass with one more head, to keep measuring it
        if self.k == 0 and self.probe_off and (self.diverged or batch == 1):
            self.since_off += 1
            if self.since_off >= self.probe_off:
                k, self.since_off = 1, 0
                self.probes += 1
        else:
            self.since_off = 0
        if k > 0 and batch > 1:
            self.diverged = True  # rows will differ in length from now on
        self.overhead_s += time.perf_counter() - t
        self.decisions += 1
        self.history.append(k)
        return k

    def observe(self, k, hist):
        if not hist or k == 0:
            return
        t = time.perf_counter()
        if self.decay < 1:
            self.s = [x * self.decay for x in self.s]
            self.n = [x * self.decay for x in self.n]
        tail = [0] * (k + 2)  # tail[j] = rows that accepted at least j drafts
        for a in range(k, -1, -1):
            tail[a] = tail[a + 1] + (hist[a] if a < len(hist) else 0)
        for j in range(k):  # head j+1: attempted by rows with >= j accepted, succeeded for rows with >= j+1
            self.n[j] += tail[j]
            self.s[j] += tail[j + 1]
        self.overhead_s += time.perf_counter() - t


def make(name, cost=None, config=None, group=None, max_k=4):
    """A controller by name: fixed_<k>, accept_only, lookup_batch, lookup_group, adaptive. config is the
    controller_config.json written by sim_controller.py (adaptive settings and lookup tables)."""
    config = config or {}
    if name.startswith("fixed_"):
        return FixedK(int(name.split("_")[1]))
    if name == "accept_only":
        return AcceptanceOnly(max_k=max_k)
    if name == "lookup_batch":
        return Lookup(config["lookup_batch"], name, max_k)
    if name == "lookup_group":
        # a group without tuning traces falls back to the per-batch table
        return Lookup(config["lookup_group"].get(group) or config["lookup_batch"], name, max_k)
    if name == "adaptive":
        return Adaptive(cost, **{**dict(max_k=max_k), **config.get("adaptive", {})})
    if name == "adaptive_ctx":  # the tuned controller, pricing each pass at the context it reads (step 7)
        return Adaptive(cost, **{**dict(max_k=max_k), **config.get("adaptive", {}), "use_ctx": True})
    if name == "adaptive_untuned":  # default settings, no offline tuning: shows what the tuning buys
        return Adaptive(cost, max_k=max_k)
    raise ValueError(f"unknown controller {name!r}")
