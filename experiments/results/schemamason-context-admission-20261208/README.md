# Eight historical overflow configurations: CPU regression

All eight reject before model generation. This is not a GPU rerun or replacement of the frozen 960-cell dataset. Preparation uses the byte-reference vocabulary, then admission uses the cached pinned Mistral-7B tokenizer. See summary.json for the original policy, source hashes, template pin and complete certificates. Implementation commit: 9ec93b66b.

Reproduce from the repository root, with the pinned tokenizer cached:

```sh
PYTHONPATH=. .venv-grammar/bin/python experiments/results/schemamason-context-admission-20261208/reproduce.py --output /tmp/schemamason-admission-new
```

The destination must not already exist. 56 targeted tests passed; tests.log retains the output. Bounds are conservative and may refuse feasible requests; they are not minimum required context. No GPU-speed or formal-proof claim follows from this check.
