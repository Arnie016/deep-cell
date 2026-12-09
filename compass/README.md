# Bird Compass

A working model of the radical-pair compass in a migratory bird's eye: quantum spin physics → the pattern the retina would carry → a small neural network that reads it. Second world in this app (the first is the cell).

| Layer | File | What it does |
|---|---|---|
| Spin physics | `physics/radical_pair.py` | Singlet yield of the [FAD•⁻ TrpH•⁺] pair in cryptochrome, 2 electrons + 4 nuclei (216 levels), for any field direction, strength and pair lifetime. `test` checks it against textbook limits; `build` writes `data/yield.json` (~4 min). |
| Retina + decoder | `js/compass.js` | 192 receptors on the forward hemisphere, shot noise, a 192-48-24-3 network (Adam, written from scratch), the flight rule. Used by both the page and node. |
| Experiments | `tools/experiments.mjs` | Trains the decoder, runs every experiment, writes `data/decoder.json` and `data/results.json`. `--reuse` skips training. |
| Page | `index.html`, `js/app.js` | Live view; every caption number comes from `results.json`. |

```bash
python physics/radical_pair.py test      # needs numpy + scipy
python physics/radical_pair.py build
node tools/experiments.mjs
```

## What the model shows (numbers from `data/results.json`)

- The yield changes by 2.1% with field direction at 50 µT and a 1 µs lifetime (0.8% once averaged around the flavin normal).
- The decoder finds the dipping end of the field line with 0.95° median error at 10⁷ radical pairs per receptor; 2.6° at 10⁵; 26° at 10³.
- Reversing the field's polarity changes nothing, exactly (Φ(B) = Φ(−B)). Inverting only the vertical component turns the decoded heading by 179°. Both match robins (Wiltschko & Wiltschko 1972).
- A horizontal field is ambiguous: confidence 0.20, answers split evenly. A bird that only ever flies "equatorward" stops at the magnetic equator (40 of 40 runs end within about 1° of it); holding course for 1,000 km and then flying "poleward" gets all 40 across. Garden warblers make this switch (Wiltschko & Wiltschko 1992).
- Fast spin relaxation (9 per µs) cuts contrast 35× and raises the error to 9.7°.
- **Where the model fails:** it reads fields from 5 to 150 µT without retraining (about 1° error throughout). Real robins are disoriented about 25% above or below the local intensity (Wiltschko 2002). So the narrow window does not come from this pair-plus-decoder alone.

## Real, assumed, left out

- **Real:** hyperfine tensors (Smith et al. 2022, arXiv:2206.07355, Tables I–II; N5/N10 principal values as in Hiscock et al. 2016), electron gyromagnetic ratio, the dipole relation tan I = 2 tan λ with a 29.4 µT equatorial field.
- **Assumed:** each receptor's cryptochromes point along the receptor and are free to spin about that axis (Ritz et al. 2000); receptors report the signalling fraction 1 − Φ_S with binomial shot noise; the bird's head is level to within 6°.
- **Left out:** exchange and dipolar coupling between the electrons, nuclear Zeeman, about 18 smaller nuclei, separate singlet and triplet decay rates, explicit radio-frequency fields, the real ganglion-cell wiring. Whether birds experience any of this as vision is a hypothesis.
