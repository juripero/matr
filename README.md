# R9700 Phase 3 storage laboratory

Read [the design](R9700_Phase3_Design.md) for the intended vLLM integration and the production memory and disk formats. The executable is a CPU reference for durability and admission decisions. Use a private local Linux directory for custom experiments. Never point this test store at existing production data.

## Run the tests

Use Python 3.10 or later on Linux. No third-party packages, privileges, GPU or model weights are required.

```bash
python3 -B -m unittest -v
```

The suite includes seven deliberate child process exits. Each child exits at one journal or checkpoint boundary. Its parent reopens the temporary directory, verifies the expected mappings and tests another write and checkpoint. All files live under Python temporary directories for these tests.

## Try a persistent cache hit

```python
from tempfile import TemporaryDirectory
from store import Layout, Store

layout = Layout("example-tenant-and-model", budget=4096*16, stride=4096, per_segment=4)
root = layout.key(None, "system prompt")
tail = layout.key(root, "question and reply")

with TemporaryDirectory() as directory:
    with Store(directory, layout) as s:
        s.offer([(root, b"A"*4096), (tail, b"B"*4096)], session=True)
        s.checkpoint()
    with Store(directory, layout) as s:
        with s.lease([root, tail]) as plan:
            assert s.read(plan) == [b"A"*4096, b"B"*4096]
            assert not s.evict_one()
        assert s.evict_one()
        assert root in s.rows and tail not in s.rows
```

The example passes synthetic keys and aligned records. A real connector must pass compatible vLLM keys instead. Read TEST_RESULTS.txt for the recorded test run. The exact timings depend on local storage.
