# Contributing to Vaso

For a first change, use Linux, Bash, Git and Python 3.11 or newer. Run the
checkout checks from the repository root before editing anything.

```bash
python3 -B tools/ci/check_source.py
```

The same command runs in [CI](.github/workflows/source.yml). It needs no
GPU, registry login, pre-existing estate or third-party Python packages.
A passing result covers the public examples, build selection, local guide
links, project guards and CPU fixtures. Native compilation and hardware
qualification require their own environments.

## Find the owner

| If you want to change | Start with | Exercise |
| --- | --- | --- |
| Packages in a profile | [Selection](foundry/tools/build_selection.py) | Compare `--explain` for both profiles and run [matrix tests](foundry/tools/build_variants_test.py). |
| How a build gets inputs | [Input store](foundry/tools/build_inputs.py) | [Archive admission tests](foundry/tools/build_inputs_test.py) use temporary stores. |
| What a launched process sees | [Execution](insula/execution/insula.sh) | [Context tests](insula/execution/context_test.py) and real [CPU acceptance](insula/execution/acceptance.py). |
| What actually compiles | [Native packages](foundry/native/) and [generator](foundry/tools/gen_plans.py) | Check [native impact](docs/agents/build-stability.md) and run the affected build. |
| How a release qualifies | [Qualification workflow](tools/release/) | Review [candidate requirements](docs/release-qualification.md) before changing a gate. |

[Follow a wheel](docs/code-tour.md#follow-one-build) to see where those
owners meet. Run a single group during development, for example

```bash
(cd foundry && python3 -B -m unittest tools.build_inputs_test)
```

## Before submitting a change

1. Read [project instructions](AGENTS.md). Keep a checkout fixed while a
   build is running. Give each concurrent build its own writable state.
2. Keep behavior with its owner and tests beside it. Include one case that
   would have failed before your fix. Update the guide if a command changes.
3. Use the [development verification steps](docs/development.md#verification)
   for the affected paths. Report commands, results and anything you could
   not run. For native changes, include which inputs cause a rebuild.
4. Review the diff for generated files, private paths and logs. Keep estates,
   credentials, binaries and raw evidence outside Git. Maintainers use the
   [snapshot workflow](docs/agents/publication.md) for public releases.
