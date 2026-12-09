# Deep Cell

**Live:** https://arnie016.github.io/deep-cell/

A visual, step-by-step explorer of the inside of a real human cell.

- **Real cell.** One HeLa cell imaged by FIB-SEM at 4 nm (Janelia OpenOrganelle `jrc_hela-2`, CC BY 4.0). The slices and every organelle mesh are that cell.
- **Real protein shapes.** Below the microscope's resolution the cytoplasm is rebuilt from Protein Data Bank structures: molecular surfaces, a 13-protofilament microtubule built from the measured tubulin lattice, actin from its measured helix, packed to the ~22% volume fraction measured in cells.
- **Mechanisms you can step through.** Brownian motion, kinesin walking, translation at the ER, TRiC folding actin, glycolysis, the proteasome — each with play / pause / step controls.
- **Sources for everything.** See [sources.md](sources.md) and the Sources panel in the app.

## Run locally

```bash
python3 tools/serve.py 8732
```

Open http://localhost:8732/ . Scroll or press **Play the tour**. Keys: `←` `→` step, `space` pause, `+` `−` zoom. Click any molecule or organelle to inspect it.

`?clean` hides the interface. `window.SIM.setE(episode, seconds)` renders a deterministic frame (used by `tools/node/shot.mjs`).

## Layout

| Path | What |
|---|---|
| `index.html` | page, styles, interface |
| `js/data.js` | all wording: episodes, captions, steps, molecule info, source chips |
| `js/scenes.js` | the six scripted mechanisms |
| `js/main.js` | renderer, timeline, map, picking, structure viewer |
| `assets/em/` | nested EM crops of one plane + bounding boxes |
| `assets/meshes/` | organelle meshes decoded from the dataset's Draco meshes |
| `assets/surf.bin`, `surf.json` | molecular surfaces, backbone traces, lattice transforms |
| `tools/` | Python pipeline that builds every asset from public data |

## Rebuild the data

Needs Python 3.10+ with `numpy scipy scikit-image scikit-learn numcodecs DracoPy pillow requests` in `tools/.venv`.

```bash
tools/.venv/bin/python -I tools/build_em.py
```
```bash
tools/.venv/bin/python -I tools/build_meshes.py mito_seg nucleus_seg golgi_seg mt-out_seg er_seg pm_seg endo_seg
```
```bash
tools/.venv/bin/python -I tools/build_pdb.py
```
```bash
tools/.venv/bin/python -I tools/build_surfaces.py
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: every molecule needs a PDB id, every number needs a citation.

## Credits and licence

Code: MIT. EM data and segmentations: Janelia COSEM / OpenOrganelle, CC BY 4.0 (Xu et al. 2021, Heinrich et al. 2021). Structures: RCSB Protein Data Bank (CC0). three.js r160 is vendored under its MIT licence.

## Second world: Bird Compass

`compass/` is a working model of cryptochrome magnetoreception — spin physics, retina pattern and a learned decoder — at `/compass/`. See [compass/README.md](compass/README.md).
