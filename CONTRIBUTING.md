# Contributing to Deep Cell

Corrections and additions are welcome. Two rules keep the project trustworthy:

1. **Every shape comes from a structure.** A new molecule needs a PDB id.
2. **Every number comes from a source.** Add a row to `sources.md` with the citation.

## Fix a caption or a number
All wording lives in [`js/data.js`](js/data.js). Edit the text, add or update the matching row in `sources.md`, open a pull request.

## Add a molecule
1. Add the entry to `MOLS` in `tools/build_surfaces.py` (PDB file, display name, base colour) and to the download list in `tools/build_pdb.py`.
2. Run both scripts (see README). They regenerate `assets/molecules.json`, `assets/surf.bin` and `assets/surf.json`.
3. Add a name / gene / one-sentence role to `INFO` in `js/data.js`.
4. To have it appear in the crowd, add it to `mix` in `buildCrowd()` in `js/main.js` with an abundance weight.

## Add a mechanism
A mechanism is one block in [`js/scenes.js`](js/scenes.js) that returns:

```js
S.myScene = {
  hero: 8,                 // a new spotlight id; give the same id to every actor
  period: 12,              // seconds per loop
  marks: [0, 3, 7],        // when each numbered step begins
  center: (t) => [x, y, z],// where the camera looks (nm)
  update(t) { /* place actors with put(index, position, quaternion) */ },
  labels() { return [{ p: [x, y, z], t: 'name', c: 'PDBID' }]; },
};
```

Then add an episode to `EPISODES`, a card with one sentence per step to `CARDS` (both in `js/data.js`), a keyframe pair in `KF` and an entry in `HERO_SCENE` (both in `js/main.js`). Scenes must be pure functions of `t`, so any frame can be reproduced.

## Check your change
```bash
python3 tools/serve.py 8732
```
Then, with Chrome installed, capture frames headlessly:
```bash
cd tools/node && npm install && node shot.mjs '[{"name":"check","e":4.6,"t":4}]'
```
Set `SHOT_DIR` to choose where screenshots are written.

## Reporting a scientific error
Open an issue with the claim as shown, what it should say, and a reference. These are treated as bugs.
