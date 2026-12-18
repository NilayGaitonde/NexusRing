"""
All-reduce microbenchmark: NexusRing (Node.share_gradients) against torch.distributed (Gloo).

Each rank holds a float32 gradient of a given size, filled with rank + 1, and all-reduces it.
The script checks the result and reports the median time per all-reduce.

One machine (spawns the ranks itself):
    python bench/bench_allreduce.py --local --world 2

Two machines (run one command per machine, rank 0 on the machine whose IP you pass):
    python bench/bench_allreduce.py --lib nexusring --rank 0 --world 2 --master 192.168.1.5
    python bench/bench_allreduce.py --lib nexusring --rank 1 --world 2 --master 192.168.1.5
    (then the same with --lib torch, and GLOO_SOCKET_IFNAME=en0 so Gloo uses Wi-Fi, not a VPN)

Options: --sizes-mb 1 4 16 64   --iters 20   --warmup 3
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def iters_for(size_mb, iters):
    return max(5, iters // 4) if size_mb >= 64 else iters


class FlatGrad(torch.nn.Module):
    """A 'model' whose only parameter is the gradient vector being reduced."""
    def __init__(self, n):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(n))


def run_nexusring(args):
    import contextlib
    import io
    from node import Node
    from data_sharing_pb2 import DataManifest

    local = args.master in ("127.0.0.1", "localhost")
    offset = args.rank if local else 0  # one machine: each rank needs its own ports
    node = Node(heartbeat_thread_port=args.base_port + offset, router_thread_port=args.base_port + 1000 + offset,
                data_thread_port=args.base_port + 1600 + offset, introductionNodeIPAddress=args.master,
                nodeID=f"Rank{args.rank}", isMainNode=(args.rank == 0), introduction_port=args.base_port,
                own_ip=os.environ.get("NEXUSRING_IP"))
    node.begin()
    node.wait_for_nodes(args.world, timeout=120)
    # Skip data distribution: declare every rank a participant directly.
    cm = node.communication_manager
    cm.current_manifest = DataManifest(nodes_taking_part=[f"Rank{r}" for r in range(args.world)])
    cm.taking_part = True
    with cm.routing_table.lock:
        cm.routing_table.table[node.id]["Taking part"] = True
    node.framework = "pytorch"

    results = []
    for size_mb in args.sizes_mb:
        n = int(size_mb * 2**20 // 4)
        model = FlatGrad(n)
        times = []
        for i in range(args.warmup + iters_for(size_mb, args.iters)):
            model.w.grad = torch.full((n,), float(args.rank + 1))
            t = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):  # share_gradients prints one line per round
                node.share_gradients(model, timeout=120)
            dt = time.perf_counter() - t
            if i >= args.warmup:
                times.append(dt)
        expected = sum(r + 1 for r in range(args.world)) / args.world  # NexusRing returns the mean
        got = model.w.grad[[0, n // 2, n - 1]].tolist()
        assert all(abs(v - expected) < 1e-5 for v in got), (got, expected)
        results.append(summary("nexusring", size_mb, times, args.world))
    node.shutdown(grace=2)
    return results


def run_torch(args):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://{args.master}:{args.base_port + 2000}",
                            rank=args.rank, world_size=args.world)
    results = []
    for size_mb in args.sizes_mb:
        n = int(size_mb * 2**20 // 4)
        times = []
        for i in range(args.warmup + iters_for(size_mb, args.iters)):
            g = torch.full((n,), float(args.rank + 1))
            dist.barrier()
            t = time.perf_counter()
            dist.all_reduce(g)  # sum
            g /= args.world     # mean, to match NexusRing
            dt = time.perf_counter() - t
            if i >= args.warmup:
                times.append(dt)
        expected = sum(r + 1 for r in range(args.world)) / args.world
        assert all(abs(v - expected) < 1e-5 for v in g[[0, n // 2, n - 1]].tolist())
        results.append(summary("torch-gloo", size_mb, times, args.world))
    dist.destroy_process_group()
    return results


def summary(lib, size_mb, times, world):
    med = statistics.median(times)
    # bus bandwidth: data each rank sends and receives in a ring all-reduce, 2 * (N-1)/N * size
    bus_mb = 2 * (world - 1) / world * size_mb
    return {"lib": lib, "size_mb": size_mb, "world": world, "iters": len(times),
            "median_ms": med * 1e3, "min_ms": min(times) * 1e3, "bus_MBps": bus_mb / med}


def print_table(rows):
    print(f"\n{'library':<12} {'size':>7} {'ranks':>5} {'median':>11} {'min':>11} {'bus bandwidth':>14}")
    for r in rows:
        print(f"{r['lib']:<12} {r['size_mb']:>5g}MB {r['world']:>5} {r['median_ms']:>9.1f}ms "
              f"{r['min_ms']:>9.1f}ms {r['bus_MBps']:>10.0f} MB/s")


def launch_local(args):
    # Gloo picks its network interface from the hostname, which can resolve to a VPN or Wi-Fi address.
    # Pin it to loopback so a one-machine run measures the library, not the network.
    env = dict(os.environ)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    rows = []
    for lib in args.libs:
        procs = []
        for rank in range(args.world):
            cmd = [sys.executable, os.path.abspath(__file__), "--lib", lib, "--rank", str(rank),
                   "--world", str(args.world), "--master", "127.0.0.1", "--base-port", str(args.base_port),
                   "--iters", str(args.iters), "--warmup", str(args.warmup), "--sizes-mb", *map(str, args.sizes_mb)]
            log = open(os.path.join(args.log_dir, f"{lib}_rank{rank}.log"), "w")
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env), log))
            time.sleep(1)
        for p, log in procs:
            p.wait()
            log.close()
        with open(os.path.join(args.log_dir, f"{lib}_rank0.log")) as f:
            found = [json.loads(line[len("RESULT "):]) for line in f if line.startswith("RESULT ")]
        if not found or any(p.returncode for p, _ in procs):
            print(f"{lib}: failed, see {args.log_dir}/{lib}_rank*.log")
        rows += found
    print_table(rows)
    out = os.path.join(args.log_dir, "results.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nraw results: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true", help="spawn every rank on this machine")
    p.add_argument("--lib", choices=["nexusring", "torch"])
    p.add_argument("--libs", nargs="+", default=["torch", "nexusring"], help="with --local")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--master", default="127.0.0.1")
    p.add_argument("--base-port", type=int, default=5555)
    p.add_argument("--sizes-mb", type=float, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--log-dir", default=os.path.join(ROOT, "bench", "logs"))
    args = p.parse_args()
    if args.local:
        os.makedirs(args.log_dir, exist_ok=True)
        launch_local(args)
        return
    rows = run_nexusring(args) if args.lib == "nexusring" else run_torch(args)
    if args.rank == 0:
        for r in rows:
            print("RESULT " + json.dumps(r), flush=True)
        print_table(rows)


if __name__ == "__main__":
    main()
