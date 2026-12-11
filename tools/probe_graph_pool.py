"""Does destroying one CUDA graph free memory that other graphs of the same pool still use?

Three graphs are captured into one pool (torch.cuda.graph_pool_handle()), each with large temporaries. One is
destroyed; torch.cuda.empty_cache() follows, as it does when torch.cuda.graph begins the next capture. The
memory the allocator holds is printed at each step, and the remaining graphs are replayed and checked.
"""

import gc

import torch


def body(x):
    y = x @ x
    z = (y * 0.001).tanh()
    return (z @ x).sum(0)


def reserved() -> str:
    return f"allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB"


def main():
    print(torch.__version__, torch.cuda.get_device_name())
    pool = torch.cuda.graph_pool_handle()
    entries = []
    for size in (4096, 3072, 2048):
        x = torch.randn(size, size, device="cuda") / size
        expected = body(x).clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            out = body(x)
        entries.append([graph, x, out, expected])
        print(f"captured {size}: {reserved()}")
    for graph, _, out, expected in entries:
        graph.replay()
        print("replay before:", float((out - expected).abs().max()))
    for step in range(2):
        graph, x, out, expected = entries.pop(0)
        del graph  # tensors kept: only the graph is destroyed
        torch.cuda.synchronize()
        print(f"destroyed one graph: {reserved()}")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"after empty_cache: {reserved()}")
        for graph, _, out, expected in entries:
            graph.replay()
            torch.cuda.synchronize()
            print("replay after:", float((out - expected).abs().max()))
    print("POOL PROBE DONE")


if __name__ == "__main__":
    main()
