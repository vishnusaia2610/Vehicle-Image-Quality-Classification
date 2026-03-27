import time


def measure_latency(func, *args, runs=10):
    total = 0
    for _ in range(runs):
        start = time.time()
        func(*args)
        total += (time.time() - start)
    return total / runs