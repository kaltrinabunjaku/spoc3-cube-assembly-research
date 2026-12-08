# SpOC-3: Programmable Cubes

Zgjidhje për sfidën **Programmable Cubes** të ESA-s (Space Optimisation Competition 3, GECCO 2024):
një grup kubash që lëvizin vetëm duke u rrotulluar rreth tehut të një kubi fqinj duhet të shndërrohet
nga konfigurimi fillestar në formën e synuar (ISS, JWST, Enterprise), ku çdo qelizë ka llojin e duhur
të kubit, me sa më pak komanda.

Sfida: https://optimise.esa.int/challenge/spoc-3-programmable-cubes/About

## Rezultatet

Të verifikuara me kodin zyrtar të vlerësimit të ESA-s (`udp.fitness`). Fitness 0 = asnjë lëvizje, −1 = ideali.

| Problemi | Kuba të saktë | Komanda | Fitness |
|---|---|---|---|
| ISS | **148 / 148** | 525 / 6 000 | **−0.9886** |
| JWST | 634 / 643 | 5 299 / 30 000 | **−0.9568** |
| Enterprise | 1462 / 1472 | 11 511 / 100 000 | **−0.9746** |

## Struktura

```
SpOC3_Programmable_Cubes/   algoritmi, zgjidhjet më të mira (*_x.npy) dhe shpjegimi i plotë (README.md)
esa_reference/              kodi zyrtar i ESA-s: vlerësuesi, rregullat e lëvizjes, të dhënat dhe problemet
```

Shpjegimi i detajuar i algoritmit dhe i çdo përmirësimi është te
[`SpOC3_Programmable_Cubes/README.md`](SpOC3_Programmable_Cubes/README.md).

## Algoritmi, shkurt

1. **Mbushje greedy me BFS**: në çdo hap, kubi i lëvizshëm (jo "articulation point") me rrugën më të shkurtër
   çohet te një qelizë bosh e synuar e llojit të tij.
2. **Renditja e ndërtimit dhe kontrolli i hyrjes**: refuzohet çdo mbushje që e bën një qelizë bosh të synuar
   të pahyrshme me rrotullim, që xhepat të mbushen para fqinjëve.
3. **Riparime**: dëbim, stafetë, perturbim, gërmim, rindërtim lokal dhe krater (gërmim i drejtuar drejt
   xhepave të mbyllur dhe kubave të ngulur me tip të gabuar).
4. **Pastrim komandash**: heqja e lëvizjeve që kthejnë kubin në të njëjtin vend dhe shkurtimi i rrugëve.

## Si ekzekutohet

```bash
pip install numpy numba matplotlib
cd SpOC3_Programmable_Cubes

# fitness-i zyrtar i zgjidhjeve të ruajtura
python verify.py ISS ../esa_reference
python verify.py JWST ../esa_reference
python verify.py Enterprise ../esa_reference

# skedarët JSON për dorëzim në https://optimize.esa.int/submit
python make_submission.py
```

Komandat për ta rillogaritur ose përmirësuar zgjidhjen janë te `SpOC3_Programmable_Cubes/README.md`
(me `export SPOC3_DIR=../esa_reference`).
