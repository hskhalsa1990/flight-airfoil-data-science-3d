# ✈️ Data Science Workshop

Flight delay prediction, airfoil noise regression and customer segmentation in Python, with rotating 3D diagrams, the equations behind them and a small local web app.

**Contents:** [3D diagrams](#-3d-diagrams) · [Pipeline](#-pipeline) · [Results](#-results) · [Numerical equations](#-numerical-equations) · [Chemical equations](#-chemical-equations) · [Run it](#-run-it) · [Languages](#-co2-calculator-in-many-languages) · [Credits](#-credits)

## 🧊 3D diagrams

| Airfoil sound surface | Customer segments |
|---|---|
| ![airfoil](airfoil_surface.gif) | ![segments](segments_3d.gif) |
| **Delay chance surface** | **CNN layers** |
| ![delay](dark_delay_surface.gif) | ![cnn](dark_cnn.gif) |
| **Training pipeline** | **Gradient descent** |
| ![pipeline](dark_pipeline.gif) | ![descent](dark_descent.gif) |
| **Dodecane molecule** | **Exhaust gases (log scale)** |
| ![dodecane](dark_molecule.gif) | ![gases](dark_gases.gif) |
| **Gases by distance** | |
| ![comparison](dark_compare.gif) | |

Download `interactive_3d.html` and open it in a browser to rotate and zoom (needs internet).

## 🔁 Pipeline

```mermaid
flowchart LR
  A[CSV data] --> B[Impute / scale] --> C[5-fold cross-validation] --> D[Best model] --> E[outputs/]
  A --> F[K-means] --> G[Customer segments]
```

## 📊 Results

### Gases by flight distance (rough, assumed factors)

| Gas (kg) | 500 mi | 1000 mi | 2000 mi |
|---|---:|---:|---:|
| CO2 | 7,484.38 | 14,968.77 | 29,937.54 |
| H2O | 3,318.95 | 6,637.91 | 13,275.81 |
| NOx | 33.80 | 67.59 | 135.18 |
| CO | 7.24 | 14.48 | 28.97 |
| SO2 | 2.90 | 5.79 | 11.59 |
| HC | 0.97 | 1.93 | 3.86 |
| soot | 0.07 | 0.14 | 0.29 |
| N2O | 0.24 | 0.48 | 0.97 |
| N2 (passes through) | 27,420.80 | 54,841.61 | 109,683.21 |
| Ar (passes through) | 468.51 | 937.03 | 1,874.06 |
| of HC: formaldehyde | 0.12 | 0.23 | 0.46 |
| of HC: acetaldehyde | 0.04 | 0.08 | 0.15 |
| of HC: benzene | 0.02 | 0.03 | 0.07 |

N₂ and argon only pass through the engine. The three "of HC" rows are part of the HC row.

### Flight delay models (5-fold cross-validation)

| Model | ROC-AUC | Average precision | Accuracy |
|---|---:|---:|---:|
| Boosting | 0.759 | 0.473 | 0.825 |
| Random forest | 0.755 | 0.465 | 0.822 |
| Logistic regression | 0.657 | 0.293 | 0.808 |
| Baseline | 0.500 | 0.192 | 0.808 |

### Airfoil models (5-fold cross-validation)

| Model | R² | Mean absolute error (dB) |
|---|---:|---:|
| Boosting | 0.951 | 1.00 |
| Random forest | 0.934 | 1.26 |
| Linear regression | 0.509 | 3.75 |
| Baseline | -0.002 | 5.64 |

### Exhaust gas factors

python emissions.py 1000

| Gas | kg per kg fuel | Source of number |
|---|---|---|
| CO₂ | 3.10 | combustion equation |
| H₂O | 1.37 | combustion equation |
| NOx | 0.014 | assumed typical cruise value |
| CO | 0.003 | assumed typical cruise value |
| SO₂ | 0.0012 | assumed 0.06 % sulfur |

### All gases for a 1000 mile flight (rough)

| Gas | kg |
|---|---|
| CO₂ | 14969 |
| H₂O | 6638 |
| NOx | 67.6 |
| CO | 14.5 |
| SO₂ | 5.8 |
| Unburned hydrocarbons | 1.9 |
| Soot (solid, not a gas) | 0.14 |

The HC and soot factors are assumed values, like NOx, CO and SO₂.

## 🔢 Numerical equations

### Metrics, scaling and clustering

Accuracy and error:

```math
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}\qquad \mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
```

```math
R^2=1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}
```

Standard scaling and the K-means objective:

```math
z=\frac{x-\mu}{\sigma}\qquad J=\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2
```

Silhouette score, where a is the mean distance within a cluster and b to the nearest other cluster:

```math
s=\frac{b-a}{\max(a,b)}
```

Strouhal number (airfoil acoustics), with frequency f, boundary layer thickness δ* and velocity U:

```math
St=\frac{f\,\delta^*}{U}
```

### Models

Logistic regression and its log loss:

```math
p=\frac{1}{1+e^{-(\beta_0+\beta^{T}x)}}\qquad L=-\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]
```

Linear regression and gradient boosting:

```math
\hat\beta=(X^{T}X)^{-1}X^{T}y\qquad F_m(x)=F_{m-1}(x)+\nu\,h_m(x)
```

Gini impurity used by decision trees:

```math
G=1-\sum_{c}p_c^2
```

### Neural network

CNN convolution, softmax and cross-entropy:

```math
c_{ij}=\max\Big(0,\sum_{u=0}^{2}\sum_{v=0}^{2}k_{uv}\,x_{i+u,j+v}+b\Big)\qquad p_c=\frac{e^{z_c}}{\sum_{m}e^{z_m}}\qquad L=-\ln p_y
```

### Optimisation, precision and recall

Gradient descent (the path in the diagram, with η = 0.1):

```math
w_{t+1}=w_t-\eta\nabla L(w_t),\qquad L=w_1^2+3w_2^2
```

First step from (-2.8, 2.5):

```math
w_1=-2.8-0.1(-5.6)=-2.24,\qquad w_2=2.5-0.1(15)=1.0
```

Precision and recall:

```math
P=\frac{TP}{TP+FP}\qquad R=\frac{TP}{TP+FN}
```

### Worked examples

CO₂ for a 1000 mile flight, assuming 3 kg of fuel per km (`python co2.py 1000`):

```math
1000\times1.609344\times3.0\approx 4828\ \mathrm{kg\ fuel},\qquad 4828\times3.10\approx 14{,}970\ \mathrm{kg\ CO_2}
```

F1 score of the delay model at threshold 0.23 (precision 0.404, recall 0.561):

```math
F_1=\frac{2PR}{P+R}=\frac{2\times0.404\times0.561}{0.404+0.561}\approx0.47
```

## ⚗️ Chemical equations

These are background for the flight data. The delay models do not use them.

### Complete combustion

Jet fuel approximated as dodecane:

```math
2\,\mathrm{C_{12}H_{26}} + 37\,\mathrm{O_2} \rightarrow 24\,\mathrm{CO_2} + 26\,\mathrm{H_2O}
```

```math
\mathrm{CO_2\ per\ kg\ fuel}=\frac{12\times 44.01}{170.34}\approx 3.10\ \mathrm{kg}
```

Nitrogen oxide formation at high engine temperatures:

```math
\mathrm{N_2+O_2\rightarrow 2NO}\qquad \mathrm{2NO+O_2\rightarrow 2NO_2}
```

### Incomplete combustion, sulfur and water

Incomplete combustion (less oxygen) gives carbon monoxide or soot:

```math
2\,\mathrm{C_{12}H_{26}} + 25\,\mathrm{O_2} \rightarrow 24\,\mathrm{CO} + 26\,\mathrm{H_2O}
```

```math
2\,\mathrm{C_{12}H_{26}} + 13\,\mathrm{O_2} \rightarrow 24\,\mathrm{C} + 26\,\mathrm{H_2O}
```

Sulfur in fuel:

```math
\mathrm{S + O_2 \rightarrow SO_2}
```

Water produced per kg of fuel:

```math
\frac{13\times 18.015}{170.34}\approx 1.37\ \mathrm{kg}
```

### Oxygen demand and atmospheric reactions

Oxygen needed per kg of fuel:

```math
\frac{37\times 32.00}{2\times 170.34}\approx 3.48\ \mathrm{kg}
```

Atmospheric reactions of exhaust gases (simplified):

```math
\mathrm{NO_2}\xrightarrow{h\nu}\mathrm{NO+O}\qquad \mathrm{O+O_2\rightarrow O_3}\qquad \mathrm{NO+O_3\rightarrow NO_2+O_2}
```

```math
\mathrm{SO_2+OH+M\rightarrow HSO_3+M}\qquad \mathrm{HSO_3+O_2\rightarrow SO_3+HO_2}\qquad \mathrm{SO_3+H_2O\rightarrow H_2SO_4}\qquad \mathrm{CO_2+H_2O\rightleftharpoons H_2CO_3}
```

## 🚀 Run it

```bash
pip install -r requirements.txt
python run.py all            # train models, results in outputs/
python report.py             # data quality and evaluation
python dashboard.py          # outputs/dashboard.html
python viz.py                # rebuild 3D diagrams
python viz_dark.py
python viz_chem.py
python comparisons.py        # comparison tables and chart
python run_all.py            # train, report and draw
python -m pytest             # tests
python check_notebooks.py
python app.py                # http://127.0.0.1:8000
```

| Command | Purpose |
|---|---|
| `python predict.py airfoil airfoil.csv` | Predict with a saved model |
| `python tune.py airfoil` | Tune boosting settings |
| `python tree.py` | Decision tree rules |
| `python best_time.py --distance 700 --day 15` | Lowest-risk departure hour |
| `python co2.py 1000` / `python emissions.py 1000` | Flight gases |
| `python co2_report.py` | CO2 by month |
| `python compare_flights.py 700 1500 --passengers 150` | Compare two flights |
| `python vision.py` | NumPy CNN on 8x8 digits |

Optional XGBoost and TensorFlow: `pip install -r requirements-extra.txt`, then `python xgb_model.py` (add `--cuda` on an NVIDIA GPU) or `python tf_vision.py`.

JSON API, while `app.py` is running: `curl "http://127.0.0.1:8000/api?Distance=1000&CRSDepTime=700"`

**Data limit:** `flights08.csv` holds January 2008 only, so estimates say nothing about other months.

## 🗂 Topics covered

| Topic | Where |
|---|---|
| Python | whole project |
| Machine learning | `run.py`, `tune.py` |
| Deep learning and computer vision | `vision.py` (CNN on 8x8 digits) |
| Data cleaning | `cleaning.py`, `feature-engineering_*.ipynb` |
| Data visualisation | `viz.py`, `dashboard.py` |

**Notebooks:** `introDS_pythonWarmup`, `Pandas_*`, `feature-engineering_*`, `dtc-rf_*`, `competition_starter*`.

**Competition:** `kick.csv` is not included. Put the real file in this folder, then run `python predictive_model.py` and `python model_tester.py`.

## 🌐 CO2 calculator in many languages

Same formula as `co2.py`; 1000 miles should give 14.97 tonnes. Zig and TypeScript use a fixed 1000 miles.

| File | Run |
|---|---|
| co2.swift | `swift co2.swift 1000` |
| co2.tcl | `tclsh co2.tcl 1000` |
| co2.ts | `tsc co2.ts --outDir ts_out && node ts_out/co2.js` |
| co2.v | `v run co2.v 1000` |
| co2.vala | `valac co2.vala && ./co2 1000` |
| co2.vb | in a .NET VB console project, replace `Program.vb`, then `dotnet run -- 1000` |
| co2.wat | `wat2wasm co2.wat`, then call `co2_tonnes(1000)` |
| co2.wls | `wolframscript -file co2.wls 1000` |
| co2.zig | `zig run co2.zig` |

### More languages (fixed 1000 mile example)

C `co2.c`, C++ `co2.cpp`, Java `Co2.java`, JavaScript `co2.js`, C# `co2.cs`, Go `co2.go`, Rust `co2.rs`,
R `co2.r`, Ruby `co2.rb`, PHP `co2.php`, Kotlin `co2.kt`, Julia `co2.jl`, Scala `co2.scala`, Perl `co2.pl`,
Lua `co2.lua`, Bash `co2.sh`, SQL `co2.sql`, Dart `co2.dart`, Haskell `co2.hs`, Fortran `co2.f90`,
MATLAB/Octave `co2.m`.

### Additional

F# `co2.fsx`, Groovy `co2.groovy`, PowerShell `co2.ps1`, Elixir `co2.ex`, Erlang `co2.erl`, Clojure `co2.clj`,
Common Lisp `co2.lisp`, Scheme `co2.scm`, OCaml `co2.ml`, Nim `co2.nim`, Crystal `co2.cr`, D `co2.d`,
Pascal `co2.pas`, Ada `co2.adb`, Prolog `co2.pro`, Objective-C++ `co2.mm`.

Test whatever is installed: `python check_languages.py`

Also AWK `co2.awk`, Racket `co2.rkt`, Raku `co2.raku`.

Also CoffeeScript `co2.coffee`, Forth `co2.fs` (Gforth), COBOL `co2.cob` (GnuCOBOL).

Also Haxe `Co2.hx`, Smalltalk `co2.st` (Pharo syntax).

Also Odin `co2.odin`, Chapel `co2.chpl`, Vim script `co2.vim` (`vim -es -c "source co2.vim" -c q`).

Also bc `co2.bc`, Make `co2.mk`, PostScript `co2.ps`.

Also Zsh `co2.zsh`, Gnuplot `co2.gp`, Nushell `co2.nu`.

Also ActionScript `co2.as`, AssemblyScript `co2.assembly.ts`, Hack `co2.hack`.

Also Janet `co2.janet`, Io `co2.io`, REXX `co2.rexx`.

Also Ballerina `co2.bal`, Red `co2.red`, Factor `co2.factor`.

## 🙏 Credits

Original course material by Cambridge Spark. No licence file was included with it, and this repository grants no rights to that material.
