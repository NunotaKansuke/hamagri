# hamagri

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24960510.svg)](https://doi.org/10.5281/zenodo.24960510)

`hamagri` builds Fourier atlases for binary microlensing and searches them for
candidate seeds. Its event pipeline turns those seeds into binary-lens
solutions with direct VBMicrolensing: a battle-royale search, an LM polish,
rho/u0 profiles and a final free-parallax fit ([Event pipeline](docs/pipeline.md)).

## Install

Python 3.10 or later and Git:

```bash
python -m pip install --upgrade "hamagri[all] @ git+https://github.com/NunotaKansuke/hamagri.git@main"
```

## Quick start

```python
import numpy as np
from hamagri import Atlas, Dataset, Geometry

data = np.loadtxt("lightcurve.dat")  # time, flux, uncertainty
dataset = Dataset(data[:, 0], data[:, 1], data[:, 2])
atlas = Atlas.open("hamagri-atlas")
geometry = Geometry(
    t0=2459000.0, u0=0.08, tE=24.0,
    coordinate_frame=atlas.coordinate_frame,
)
best = atlas.search([dataset], [geometry]).candidates[0]
print(best.s, best.q, best.rho, best.alpha, best.chi2)
```

The curated atlas (~72 GB) is prepared as a separate data release; public download hosting is being arranged. See [Atlas data](docs/atlas-data.md) for its format and release status.

## Related project

[AdaMGrid](https://github.com/zhangjiyuan22/AdaMGrid) is an adaptive magnification-map grid-search project for binary and triple microlensing. `hamagri` focuses on Fourier-atlas searches for binary lenses; its map-generation guide includes the AdaMGrid default parameter grid.

## Documentation

[API](docs/api.md) · [Event pipeline](docs/pipeline.md) · [Atlas data](docs/atlas-data.md) · [Accuracy](docs/accuracy.md) ·
[Coordinate frames](docs/coordinate-frames.md) · [Theory](docs/theory.md) ·
[Map generation](docs/map-generation.md) ·
[Distributed generation](docs/distributed-generation.md)

## Citation

If you use `hamagri`, please cite the archived release on Zenodo:
[10.5281/zenodo.24960510](https://doi.org/10.5281/zenodo.24960510) (all versions;
v0.2.0 is [10.5281/zenodo.24960511](https://doi.org/10.5281/zenodo.24960511)).
See also [CITATION.cff](CITATION.cff).

The 200-event Roman recovery test in the accompanying paper was run with the
research version of the pipeline, which evaluates the LM Jacobian with lcbinint
instead of finite differences. That code is archived, together with the inputs
and outputs of the run, in a separate reproduction package:
[10.5281/zenodo.24960583](https://doi.org/10.5281/zenodo.24960583).

## Acknowledgments

OpenAI Codex and Anthropic Claude Code were used as coding assistants during development.

## License

MIT. Follow the license and citation requirements of VBMicrolensing and JAX.
