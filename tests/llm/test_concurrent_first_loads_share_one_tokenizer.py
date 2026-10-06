"""A freshly spawned worker's first compile starts L Reasoners whose
compactors each load the tokenizer within the same moment, before any of
them has finished importing ``transformers``. Every one gets the one cached
tokenizer, and the worker prints no ``transformers`` advisory."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Five threads (L = 5), each starting 10 ms after the last, call
# load_tokenizer in a process that has not imported transformers yet.
CHILD = r"""
import json, os, sys, threading, time
os.environ["SEARCH_COMPACT_TOKENIZER_NAME"] = sys.argv[1]
from worlds.llm.tokenizer import load_tokenizer
got = [None] * 5
def load(i):
    time.sleep(0.01 * i)
    try:
        tok = load_tokenizer("inkling-small")
        got[i] = None if tok is None else id(tok)
    except Exception as exc:
        got[i] = f"{type(exc).__name__}: {exc}"
threads = [threading.Thread(target=load, args=(i,)) for i in range(5)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(json.dumps(got))
"""


@pytest.fixture(scope="module")
def first_loads(tiny_tokenizer):
    env = {k: v for k, v in os.environ.items() if k != "TRANSFORMERS_NO_ADVISORY_WARNINGS"}
    done = subprocess.run([sys.executable, "-c", CHILD, str(tiny_tokenizer)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def test_every_reasoner_gets_the_one_tokenizer(first_loads):
    got, _ = first_loads
    assert all(isinstance(g, int) for g in got), got
    assert len(set(got)) == 1, got


def test_the_worker_prints_no_transformers_advisory(first_loads):
    _, stderr = first_loads
    assert "PyTorch was not found" not in stderr
