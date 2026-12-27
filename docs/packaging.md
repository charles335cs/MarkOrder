# Building the Python package

Run the following from a clean checkout. The build reads the package configuration from [pyproject.toml](../pyproject.toml) and derives the package identifier from Git. Runtime dependencies come from [requirements.txt](../requirements.txt). [README.pypi.md](../README.pypi.md) supplies the project description with absolute links.

~~~sh
python -m pip install -r requirements.txt
python -m pip install --upgrade build twine
python -m unittest discover -s tests
python -m build
python -m twine check --strict dist/*
~~~

The test suite skips checkpoint-dependent checks when the corresponding weights are missing. To exercise both inference paths, run `python -m markorder download --model order` and `python -m markorder download` before running the tests.

Use a fresh output directory for every build. The build produces a source distribution and a universal Python wheel. Both checkpoints stay on [GitHub Releases](https://github.com/charles335cs/MarkOrder/releases). Both distributions include the DINOv3 license.

## Check the installation

In a separate virtual environment, replace the wheel path with the exact file from `dist`. Run the following outside the checkout with an original 256 × 256 RGB PNG.

~~~sh
python -m pip install /path/to/wheel.whl
python -m pip check
python -m markorder --help
markorder download --model order
markorder verify --model order
markorder reconstruct --image photo.png --output runs/smoke
~~~

Check that the output includes `intermediate.png`, `first.png`, `second.png` and `residuals.npz`. To test the source distribution, repeat in another clean environment with the source archive. Building and checking the package do not publish anything. See the [Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/) for release instructions.
