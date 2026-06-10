import time
import psutil
import torch

def benchmark(model, image, runs=100):
    latencies = []

    for _ in range(20):
        _ = model(image)

    torch.cuda.synchronize()

    for _ in range(runs):
        start = time.time()

        with torch.no_grad():
            _ = model(image)

        torch.cuda.synchronize()

        end = time.time()

        latencies.append((end - start) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    fps = 1000.0 / avg_latency

    ram = psutil.virtual_memory().used / (1024**3)

    return {
        "fps": fps,
        "latency": avg_latency,
        "ram": ram
    }