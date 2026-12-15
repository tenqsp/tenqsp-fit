# The example data

The measured data in this folder come from published studies and are copied, unchanged, from
the software packages that distribute them. They are not part of tenqsp-fit, and the
project's Apache-2.0 licence does not cover them. Cite the original studies when you use
them. The simulated data (`timekill.csv`, made by `make_timekill.py`, and `iv.csv` and
`oral.csv`, made by `make_iv_oral.py`, and `nested.csv`, made by `make_nested.py`) are the
project's own;
`parent_metabolite.csv` is a Monolix demo data set with no study given (see below).

## theoph.csv: theophylline

Twelve subjects, an oral dose of theophylline (`Dose`, mg/kg) and eleven plasma
concentrations each (`conc`, mg/L) over 24 hours (`Time`); body weight `Wt` (kg).

- Study: Boeckmann AJ, Sheiner LB, Beal SL. *NONMEM Users Guide, Part V*. NONMEM Project
  Group, University of California, San Francisco; 1994.
- Copied from: R's `datasets` package, `Theoph`.

## phenobarb.csv: phenobarbital in newborns

Fifty-nine preterm newborns, phenobarbital given intravenously for seizure prevention,
measured during routine care: a few concentrations per infant. One row per dose or
measurement: `Subject`, birth weight `Wt` (kg), 5-minute Apgar score `Apgar` and whether it
is at least 5 (`ApgarInd`), `time` (h), `dose` (µg/kg), `conc` (µg/L), as the source gives them.

- Study: Grasela TH Jr, Donn SM. Neonatal population pharmacokinetics of phenobarbital
  derived from routine clinical data. *Dev Pharmacol Ther*. 1985;8(6):374–383.
- Copied from: R's `nlme` package, `Phenobarb`.

## warfarin.csv: warfarin concentrations and clotting response

Thirty-two subjects, one oral dose of warfarin (`amt`, mg) at time 0, then plasma warfarin
concentrations (`dvid` 1, mg/L) and the prothrombin complex activity (`dvid` 2, PCA, % of
normal) over up to 144 hours (`time`); body weight `wt` (kg), `sex` and `age` (years) as in
the source.

- Studies: O'Reilly RA, Aggeler PM, Leong LS. Studies on the coumarin anticoagulant drugs:
  the pharmacodynamics of warfarin in man. *J Clin Invest*. 1963;42(10):1542–1551.
  O'Reilly RA, Aggeler PM. Studies on coumarin anticoagulant drugs: initiation of warfarin
  therapy without a loading dose. *Circulation*. 1968;38(1):169–177.
- Copied from: the warfarin demo data distributed with Monolix, as included in the R
  package `monolix2rx` (`cov/data/warfarin_data.csv`). Missing values, written `.` there,
  are empty here.

## parent_metabolite.csv: a drug and its metabolite

Eighty subjects, one oral dose (`AMOUNT`, 1000) at time 0, then the parent drug (`OBSID`
`1_Cp`) and its metabolite (`2_Cm`) in plasma at 16 times up to 120 hours (`TIME`, `OBS`).
`CENS` is 1 for a parent value below the limit of quantification: `OBS` then holds the
limit, 0.1, and `LIMIT` the lowest value it could have, 0. Each subject's parent rows come
before its metabolite rows, as Monolix reads them (sort by `ID` and `TIME` for tenqsp-fit).

- Source: the parent–metabolite demo of Monolix (Lixoft), as included in the R package
  `monolix2rx` (`theo/data/parent_metabolite_data.csv`), unchanged (`.` marks an empty
  cell; the file starts with a byte-order mark). No study is given for it. It appears to
  be simulated: every subject is sampled at the same times, and the fits recover round
  values (spreads between subjects of 0.10, error SDs of 0.10 and 0.20).
