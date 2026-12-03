"""Load-generating client process for serve_bench.py (step 5). Standard library only, so spawning it is cheap and it
never touches the GPU.

Each client process simulates some of the users. A user is closed-loop: it sends a request (a tokenised prompt and the
number of tokens to generate), waits for the answer, and sends its next request at once. A user is active from
`start` to `stop` seconds after the run starts (the load ramp); `cycle` makes it go round its request list until
`stop`, otherwise it stops after its last request. Times are time.monotonic(), which on Linux is one system-wide clock,
so the server's and the clients' timestamps can be compared directly.

Messages (multiprocessing queues):
  control  ("run", run_id, t0, users) | ("stop",)
  request  (run_id, rid, client, user, group, prompt, n_new, t_send)        client -> server, one shared queue
  answer   ("resp", run_id, rid, result_dict) | ("abort", run_id)          server -> this client
  results  ("ready", client) once at start | (client, run_id, records) after its users finish   client -> server
"""
import queue
import time


def client_main(cid, req_q, resp_q, ctl_q, res_q):
    res_q.put(("ready", cid))
    while True:
        msg = ctl_q.get()
        if msg[0] == "stop":
            return
        _, run_id, t0, users = msg
        res_q.put((cid, run_id, run_users(cid, run_id, t0, users, req_q, resp_q)))


def run_users(cid, run_id, t0, users, req_q, resp_q):
    """users: list of dicts {user, start, stop, cycle, reqs: [(rid, group, prompt, n_new), ...]}. Returns one record
    per answered request."""
    state = [dict(u, i=0, started=False) for u in users]
    pending, records = {}, []

    def send(u):
        reqs = u["reqs"]
        if not reqs or (u["i"] >= len(reqs) and not u["cycle"]) or time.monotonic() - t0 >= u["stop"]:
            return False
        rid, group, prompt, n_new = reqs[u["i"] % len(reqs)]
        if u["i"] >= len(reqs):
            rid = f"{rid}#{u['i'] // len(reqs)}"  # a repeated request needs its own id
        u["i"] += 1
        t = time.monotonic()
        pending[rid] = u
        req_q.put((run_id, rid, cid, u["user"], group, prompt, n_new, t))
        return True

    while time.monotonic() < t0:
        time.sleep(min(0.005, max(0.0, t0 - time.monotonic())))
    while True:
        now = time.monotonic() - t0
        for u in state:
            if not u["started"] and now >= u["start"]:
                u["started"] = True
                send(u)
        if not pending and all(u["started"] for u in state):
            break  # nothing in flight and no user will send again
        later = [u["start"] for u in state if not u["started"]]
        timeout = 0.5 if not later else max(0.0, min(0.5, min(later) - now))
        try:
            msg = resp_q.get(timeout=timeout)
        except queue.Empty:
            continue
        if msg[1] != run_id:
            continue  # left over from an earlier, aborted run
        if msg[0] == "abort":
            break
        _, _, rid, res = msg
        u = pending.pop(rid, None)
        if u is None:
            continue
        res["t_recv"] = time.monotonic()
        records.append(res)
        send(u)
    return records
