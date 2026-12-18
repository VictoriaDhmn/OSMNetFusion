# Contributing

## Set up 

Create the project environment from the repository root:

```bash
conda env create -f environment.yml
conda activate osmnetfusion
python -m pytest
```

Alternatively, follow the virtual-environment installation instructions in the README and install the test dependencies with `python -m pip install -e ".[test]"`.

## Changes and issues

Please open an issue before proposing a substantial change. Pull requests should explain the change and include relevant tests. Run `python -m pytest` before submitting.

For questions, contact the maintainer via [email](ldahmen@ethz.ch).
