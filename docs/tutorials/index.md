# Tutorials

Each tutorial fits one model and answers one question a modeller would ask of the data. The
models follow [TenQSP's tutorials](https://tenqsp.github.io/tenqsp/tutorials/) where they can:
the same model, now fitted. Every section ends with checks: against a published or reference
fit for real data, and against the values the data were simulated from otherwise, so you can
see that each answer is right.

| | Tutorial | Question |
|---|---|---|
| 1 | [Theophylline](01_theophylline.ipynb) | does one subject, then all twelve, give the textbook values; what does a population fit add? |
| 2 | [Transit delay and absorption](02_transit_absorption.ipynb) | can the data tell a transit delay from slow absorption; which interval to trust? |
| 3 | [Phenobarbital in newborns](03_phenobarbital.ipynb) | what do weight and Apgar score explain in sparse routine data; does the fit match NONMEM's? |
| 4 | [Myelosuppression](04_myelosuppression.ipynb) | from a dose-ranging study to a dose: what decides the fraction of patients with grade 4 neutropenia? |
| 5 | [Warfarin](05_warfarin.ipynb) | the fit next to Monolix's, also by SAEM; is a smaller volume in women about sex, or about weight? |
| 6 | [A drug and its metabolite](06_parent_metabolite.ipynb) | does SAEM reach Monolix's fit, censored values included; what do the data not determine? |
| 7 | [Is the model right?](07_model_checking.ipynb) | one exponential or two for indomethacin: what do residual patterns, the VPC, NPDE and cross-validation say, and does the fit reach the maximum likelihood? |
| 8 | [Two experiments, one model](08_several_experiments.ipynb) | an antibiotic in broth and in infected mice: what the two experiments share, what each keeps, and what a missing `censor` line costs |
| 9 | [What the data determine](09_what_the_data_determine.ipynb) | phage killing bacteria, counted one way only: how wide is the interval really, could any such data settle it, what to measure next, and is the answer the grid's? |
| 10 | [How much do the priors decide?](10_how_much_do_priors_decide.ipynb) | four samples a subject: which estimates are the data's and which the priors', by power scaling |

Each tutorial is a plain Python file in the repository (`docs/tutorials/`), run by the test
suite, so it cannot go out of date. To open one as a notebook:
`python docs/tutorials/build.py 01` writes `docs/tutorials/01_theophylline.ipynb` (it needs
the `docs` extra: `pip install -e ".[docs]"`).
