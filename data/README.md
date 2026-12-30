# Dataset acquisition and provenance

The original dataset is the supplementary workbook associated with:

A. S. Al-Dogail and R. N. Gajbhiye (2021). *Dataset of flow experiment: Effects of density, viscosity and surface tension on flow regimes and pressure drop of two-phase flow in horizontal pipes*. Data in Brief, 38, 107396.

- Source article: https://doi.org/10.1016/j.dib.2021.107396
- Supplementary filename: `1-s2.0-S2352340921006788-mmc1.xlsx` (local browser downloads may append "(2)" to the filename).
- SHA-256 of the workbook used for the archived experiments: `5d9553d995a5d0c2ea87b8fb39667d45bb2f43ce28eed66fc41fabda6def7c77`.
- Worksheet: `Pressure drop data` (the original runner uses `header=1`).
- Observations: 1,170 measured pressure drops, 234 in each of five air–liquid systems.
- Inputs: liquid density, liquid viscosity, surface tension, liquid and gas superficial velocities.
- Target: signed pressure drop. Negative and zero measurements are retained. The code converts measurements to SI units and computes RMS scales using training rows only; system identity is a grouping variable, not an input feature.

Obtain the workbook from the supplementary material via the DOI above and place it in this directory or supply its path to the runner. The original workbook is intentionally not redistributed here. Archived prediction CSVs in this preparation package omit the original measured-pressure values. The verifier reconstructs targets from the independently acquired workbook using zero-based source row indices and the same SI conversion as the original experiment. The workbook is not included. The cited data article is distributed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/); this notice does not establish redistribution rights for the supplementary workbook. The article and workbook are third-party materials and are not relicensed by this project. Do not publish the workbook or files containing measured targets unless the applicable rights have been confirmed.
