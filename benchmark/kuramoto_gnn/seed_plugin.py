"""pytest plugin for the seed sweep: reseeds before every test.

    KURAMOTO_TEST_SEED=<n> pytest -p seed_plugin <tests>

PyTorch's default generator starts from the same seed in every process, so
the unseeded Kuramoto tests draw the same random inputs on every run. This
plugin seeds `torch`, `random` and `numpy` before each test with a value
derived from <n> and the test's node id, so each sweep seed gives every test
different random inputs (tests that call `torch.manual_seed` themselves keep
their own inputs).
"""
import os
import random
import zlib

import numpy as np
import torch


def pytest_runtest_setup(item):
    base = int(os.environ['KURAMOTO_TEST_SEED'])
    seed = (base * 1000003 + zlib.crc32(item.nodeid.encode())) % 2**31
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pytest_report_header(config):
    return f"seed sweep: KURAMOTO_TEST_SEED={os.environ['KURAMOTO_TEST_SEED']}"
