# Same Magic = Same Geometry?

**Bo-Xuan Ge** · [Numerical checks (PDF)](Supplement.pdf) · [Verification guide](verification/README.md) · [Exact results](verification/report_exact.json) · [Full results](verification/report.json) · [Figures](verification/Figs/)

Two perturbations of a holographic code can agree in eight leading resource coefficients and still differ in whether one set of edge weights accounts for the regional entropy responses. This repository contains the inputs and calculations for the triangle bridge and the two squares sharing an edge.

![The two six-vertex networks, with the decoded region and cut bonds marked](verification/Figs/networks.png)

The proofs are in the article and its appendices. The [verification report](Supplement.pdf) (sections S1–S16) describes the independent numerical checks. The [guide to the paper](#guide-to-the-paper) links each result to the relevant code and data in [verification/](verification/). You can copy the [reproduction commands](#reproduce-the-results) below.

## Check the files first

Download the repository or clone it and open a terminal at its root. A standard Python installation suffices. The first command checks the PDF, this README and the earlier calculations. The second check covers the files in [verification/](verification/).

```sh
python -B check_integrity.py
cd verification
python -B check_files.py
```

The files in this directory include the source files, two frozen inputs in [inputs.zip](verification/charts/dense/inputs.zip), certificates, numerical results, documentation and six figures. The SHA-256 digest of [manifest.sha256](verification/manifest.sha256), with LF line endings, is

```text
3181f541d167d483521bb81a69af8e0e2023ed5f260e719694624ca3ca5f8814
```

The first 16 characters identify this set of files in the manuscript. The digest checks file identity. The scripts below test the calculations.

## Reproduce the results

Use a fresh working copy and a Python virtual environment. Run the commands in this section from `verification/`. The pinned environment uses 64-bit CPython 3.13.3. For other supported environments see [requirements.txt](verification/requirements.txt) and the [installation notes](verification/README.md#running-the-verification).

```sh
python -m pip install -r requirements-tested.txt
```

Choose either run. The full calculation includes all exact checks.

| Calculation | Command | Output |
| --- | --- | --- |
| Integer, rational and finite-field certificates, 19 stages | `python -B verify.py --exact` | [report_exact.json](verification/report_exact.json) |
| Certificates and independent numerical tests, 48 stages | `python -B verify.py --keep` | [report.json](verification/report.json) and the intermediate data |

Both runs rebuild the calculations in a temporary directory from the Python sources and the two generator arrays. They finish with `PASS` on success. The full run needs several GB of available memory and a writable temporary directory. Leave Python assertions enabled. Each run refreshes its report. The `--keep` option also replaces intermediate results, so check the original files before running it.

To check the paired readouts and error factors in S16 and redraw all six figures, use the supplied results or the output of the full run with `--keep`.

```sh
python -B readouts.py
python -B figures.py --out plots
```

These two commands run separately from the 48 stages. The first reads the [finite-strength measurements](verification/finite/bilateral.json) and the exact response matrices, then writes [readouts.json](verification/readouts.json). To regenerate the physical measurements themselves, use the full run with `--keep`. The second command writes six 600 dpi PNGs and plotting data to `plots/`. The [manuscript figures](verification/Figs/) remain unchanged.

## Guide to the paper

In the table, B1 denotes the first subsection of Appendix B. S1–S16 refer to the [verification report](Supplement.pdf). For the excluded regions, Table IX in Appendix C3 gives the witnesses and S3 explains how to check them against [the reference data](verification/reference/design.json).

| Calculation | Article | Verification report | Code and data |
| --- | --- | --- | --- |
| Physical inputs, normalisation and the eight resource coefficients | Section II, Appendix A | S1, S6 | [Generators](verification/charts/dense/inputs.zip), [exact forms](verification/charts/dense/exact_resources.py), [dense reconstruction](verification/charts/dense/resources.py) |
| Equal-resource families, matched controls and continuation | Sections III B and VIII, Appendix B, subsections 1, 5 and 6 | S6–S7 | [Chart bounds](verification/charts/theorem.py), [certificates](verification/charts/certificate.json), [continuation](verification/charts/numerical/trace_paths.py) |
| Disconnected regions, Bloch directions and the extra terminal | Sections III and VI–VII, Appendix B2–B4 | S6–S7 | [Joint Pauli contractions](verification/disconnected/exact_joint.py), [source directions](verification/directions/single_source.py), [whole-vertex tests](verification/directions/whole/) |
| Tied minimum cuts and one bit per output | Section III C, Appendix B7 | S12 | [Cut enumeration](verification/degenerate/exact.py), [maximum flows](verification/degenerate/numeric.py) |
| Reference fit on the square with region 03 | Section V B, Appendix C1 | S2 | [Pauli coefficients](verification/reference/square.json), [eigenvalue bounds](verification/reference/design.json) |
| Largest compatible lists and excluded regions | Section V, Appendix C3, Table IX | S3 | [Exclusion tests](verification/reference/design.py), [witnesses](verification/reference/design.json) |
| Mixed responses at exterior hubs | Section V, Appendix C2 | S4 | [Regional contractions](verification/reference/exact.py), [bridge](verification/reference/bridge.json) and [square](verification/reference/square.json) |
| Shared coefficients, ranks and residuals | Section V, Appendix C4 | S5 | [Design matrices](verification/reference/design.py), [rank and residual data](verification/reference/design.json) |
| Five-region choices and additional observations | Sections IV B and IV D, Appendix D1–D2 | S8–S9 | [Exact ranks and pairs](verification/recovery/exact.json), [independent ranks](verification/recovery/dense.json) |
| Recovery loss, its three terms and fixed product decoding | Sections IV A and IV C, Appendices A2–A3 and D3 | S10, S14 | [Three terms](verification/recovery/split.py), [product bound](verification/recovery/product.py), [dense check](verification/recovery/dense_split.py), [composition law](verification/balance.py) |
| Global identification and sensitivity to the choice of regions | Section IV E, Appendix D4 | S11, S16 | [Designs](verification/recovery/design.py), [ellipse tests](verification/recovery/design_minimum.py), [second solutions](verification/recovery/design_intersections.json), [conditioning](verification/recovery/design_dense.py) |
| Finite-strength entropy and Taylor coefficients | Section IX A, Appendix E1 | S13–S14 | [Polar encoder](verification/finite/check.py), [Taylor coefficients](verification/finite/taylor.py), [stress tests](verification/finite/stress.py) |
| Change of sign and opposite control displacements | Sections IX B–C, Appendix E2 | S15–S16 | [Exact derivatives](verification/finite/nonzero.py), [physical evaluation](verification/finite/bilateral.py), [paired readouts](verification/readouts.py) |

The exact bounds in the paper apply on the stated domains. Numerical minima are sample values. Matching the leading coefficients does not imply equality at finite strength.

## Earlier calculations

The directories S39, S50, S56 and S59 refer to earlier calculations. Their numbers are unrelated to the sections of the verification report. Their [original instructions](https://github.com/boxuange/same-magic-different-geometry/blob/51e7d46d0d075655c17a25001534b8413523d93c/README.md) describe the archived Gram bounds and the scope of those checks. The root-level `requirements.txt` and `verify_all.py` belong to that workflow. The current calculations use the same two generator arrays as S50 and S56.

## Citation and reuse

Please cite Bo-Xuan Ge, *Same Magic = Same Geometry?*, together with the [repository](https://github.com/boxuange/same-magic-different-geometry) and the commit or manifest digest used for your calculation. No source-code licence has been granted.
