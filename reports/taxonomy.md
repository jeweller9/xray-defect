# Class Taxonomy — RIAWELC

## Original Dataset (Standard Naming)
The RIAWELC dataset (Totino et al., 2022) contains 4 classes:
- **ND** — No Defect
- **LP** — Lack of Penetration
- **PO** — Porosity
- **CR** — Cracks

## Local Project Mapping ("DB - Copy" version)
The version used in this project uses Italian class names:
- **NoDifetto** = ND (No Defect)
- **Difetto1** = LP (Lack of Penetration)
- **Difetto2** = PO (Porosity)
- **Difetto4** = CR (Cracks)

*Note: There is no "Difetto3" in the dataset. This is a known quirk of the Italian labeling.*

## Usage in Service
The ML model is trained on these 4 classes. The UI displays the raw dataset names
(`Difetto1`, etc.) to maintain compatibility with the original annotations.
