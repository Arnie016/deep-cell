# Deep Cell — sources for every number shown

| Claim on screen | Value | Source |
|---|---|---|
| Cell imaged | Wild-type interphase HeLa cell, `jrc_hela-2` | Janelia OpenOrganelle; figshare DOI 10.25378/janelia.13114211 (CC BY 4.0) |
| Voxel size | 4 × 4 × 5.24 nm (x, y, z) | dataset `.zattrs` (s0 scale 5.24, 4.0, 4.0) |
| Volume / imaging time | 48 × 6.4 × 33 µm; acquired over 22 days | dataset description (Scigantic / Janelia figshare) |
| Voxel grid | 12000 × 1600 × 6368 = 1.22 × 10¹¹ voxels | `s0/.zarray` shape |
| Organelle meshes | 421 mitochondria, 3 nucleus segments, 8 Golgi, 24 ER, 4,412 microtubule segments, 5,617 endosomes, 3 plasma-membrane segments | counted from `neuroglancer/mesh/*_seg` in the public bucket (this build) |
| Segmentation method | ML segmentation of 35 organelle classes at 4–8 nm | Heinrich et al. 2021, Nature 599:141 |
| Ribosome puncta | 82 in a 1.6 × 1.6 µm window (2.56 µm²) of raw 4 nm data | this build (`tools/`, conservative detector) |
| Ribosome density estimate | ≈1,070 per µm³ (82 / 2.56 µm² / 0.03 µm effective section) | derived; order-of-magnitude only |
| HeLa ribosomes | 3.3 M (Duncan & Hershey); 9.5 M (Wolf & Schlessinger) per cell | BioNumbers 107552, 107347 |
| HeLa cell volume | ~2,600 µm³ | Duncan & Hershey, as tabulated in PMC6888934 |
| Volume occupied by macromolecules | 20–30% typical cell interior | Ellis 2001, Curr Opin Struct Biol 11:114; Ellis 2001 TIBS 26:597 |
| Macromolecule concentration | 300–400 g/L in *E. coli* | Zimmerman & Trach 1991 (via Ellis 2001) |
| Protein number density | 2–4 million proteins per µm³ | Milo 2013, BioEssays 35:1050 |
| Activity coefficient under crowding | ~10 at 20% occupancy, ~100 at 30% (equal-size crowders) | Minton, via Nakano et al. review (PubMed 18331845) |
| Polysome spacing on membranes | mean 28 nm between ribosomes | Mahamid et al. 2016, Science 351:969 |
| Kinesin step | 8 nm per ATP, hand over hand; ~800 nm/s; stall ≈ 6 pN | Svoboda 1993; Schnitzer & Block 1997; Visscher 1999; Yildiz 2004 |
| Tubulin lattice | 8.14 nm dimer repeat; lateral neighbour offset 0.94 nm; tube closed with 13 protofilaments (3-start helix, one seam) | rigid-body transforms measured between chains of PDB 3J6F (itself a 14-protofilament tube; subunit pose and lateral spacing kept, 13 used because that is the usual number in cells) — `tools/build_surfaces.py` |
| Kinesin on tubulin | motor domain docked 14.9 nm from the tube axis | pose taken from PDB 3J8Y after superposing its tubulin on the lattice (RMS 1.2 Å) |
| Actin filament | rise 2.752 nm, twist −166.6° per subunit | measured between adjacent chains of PDB 6DJO; agrees with Chou & Pollard 2019 |
| GFP diffusion | 87 µm²/s in water, ≈27 µm²/s in cytoplasm | Swaminathan, Hoang & Verkman 1997 |
| Translation rate | ≈5.6 amino acids per second | Ingolia, Lareau & Weissman 2011 |
| Proteasome products | peptides of ~3–22 amino acids; ≥4 ubiquitins as the signal | Kisselev 1999; Thrower 2000 |
| Model packing result | 22.0% volume, ~273 g/L, 10,698 free complexes (11,565 molecules with filaments and actors) in 180 × 180 × 156 nm | this build (`js/main.js` buildCrowd) |
| Protein volume per mass | 1.21 Å³/Da | standard partial specific volume (~0.73 mL/g) |

## PDB entries (titles verified via RCSB API)
4UG0 human 80S ribosome · 5GJR human 26S proteasome · 7LUM human TRiC · 2CG9 yeast Hsp90–Sba1 · 1U8F human GAPDH · 3B97 human enolase 1 · 1T5A human PKM2 · 4ALD human aldolase A · 1CLL calmodulin · 1UBQ ubiquitin · 1EHZ yeast tRNA-Phe · 6DJO ADP-actin filament · 3J6F microtubule (tubulin dimer + lattice) · 3J8Y kinesin motor domain on tubulin · 4C0S eEF1A2 · 1HKB hexokinase 1 · 1IAT GPI · 4XYJ PFK-1 (platelet) · 1WYI TPI · 3C39 PGK1 · 1YFK PGAM1 · 1I10 LDHA · 1EMA GFP

## How molecular shapes are made
Each protein's surface is a Gaussian density summed over its Cα (and RNA P) atoms, contoured at the level where the enclosed volume equals mass × 1.21 Å³/Da. Colour = one tint per chain with a light N→C shade; RNA has its own colour. The inspector's backbone view draws the actual Cα trace, so helices keep their right-handed twist. Nothing is mirrored anywhere in the pipeline.

## Honest simplifications
- Molecule positions, orientations and motion are modelled (random sequential packing + illustrative jitter), not measured.
- Surfaces are low-resolution envelopes (no side chains). The crowd uses a coarser level of detail than the spotlighted actors.
- Mechanism scenes are scripted from the cited papers and slowed down; conformational changes inside a protein (lid closing, neck-linker docking) are described in text, not animated at atomic level.
- Sec61, the kinesin stalk, mRNA, nascent chains, lipids and small metabolites are schematic beads; metabolites and ATP are drawn enlarged.
- Glycolytic enzymes are placed in a ring for legibility; in the cell each hand-off is a diffusive search.
- Soluble mix is representative, not a full proteome; water and ions are omitted.
- Organelle meshes are coarse levels of detail of the published segmentations. The opening "taken apart" view moves real pieces; their shapes are unchanged.
