# Contributing

Run `python3 tools/verify.py --plans` from the repository root before proposing a change. The checks cover syntax, links, protocol invariants and offline tests. GPU measurements have separate prerequisites in the [reproduction guide](docs/USAGE.md).

For a numerical or performance change, document the baseline, hardware class, checkpoint, prompts, seeds, precision and timing boundaries. Include aggregated results and any quality or memory trade-offs. Record changes to source revisions or datasets in their corresponding locks.

Keep local configuration, credentials, machine identifiers, raw traces, weights and generated videos out of commits. Follow the [security guidance](SECURITY.md) when sharing a reproducer.
