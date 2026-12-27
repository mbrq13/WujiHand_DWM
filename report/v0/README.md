# Differentiable World Models for Fingertip Locomotion with a WUJI Robotic Hand

Mitshell Ramos · Technical Report v0 · [PDF](main.pdf) · [Evidence register](provenance/README.md) · [BibTeX](references.bib)

This is a simulation study of a 20-actuator right hand. The 81.63 cm traversal is a fixed-command **PPO** replay. Checkpoint 2099 uses the middle fingertip above the load threshold for one of 1,000 samples. Five-digit participation passes in two of its 16 randomized trials. The historical 302r10 stance, the DMO continuations and the from-scratch crawl model have separate protocols. See Sections VII–X before comparing results.

[![PPO 2099 in MuJoCo with initial-heading distance and measured support intervals](figures/overview.png)](main.pdf)

## Build the report without experiment files

Run these commands from the directory containing `main.tex`. The included figures, table fragments, bibliography and class suffice. A recent TeX Live installation with pdfLaTeX, latexmk, BibTeX, newtx, natbib, unsrtnat, microtype, booktabs, mathtools, capt-of and hyperref is suitable. The verification step uses Poppler.

```sh
make
make verify
pdfinfo main.pdf
pdffonts main.pdf
```

The build uses `build/` for auxiliary files. The second target renders each page as `build/page-NN.png`. A clean paper build is independent of Python and MuJoCo. PDF timestamps can vary.

## Reproduce the numerical work inside the original repository

Keep this directory at `report/v0` in [WujiHand_DWM](https://github.com/mbrq13/WujiHand_DWM). The Git history, local additions listed in [snapshot.json](provenance/snapshot.json), prepared WUJI meshes, `outputs/repositories/`, and archived experimental outputs are required for this step. The paper archive omits model weights, meshes and raw training stores. A fresh public clone may lack these inputs. Use trusted checkpoints only. Some historical PyTorch files include serialized objects.

Use the existing project environment or restore it with the repository's locked dependencies and visualization extra. The checks here used Python 3.13.7, NumPy 2.5.5, PyTorch 2.15.0+cu132, MuJoCo 4.0.1, SciPy 1.18.1, Matplotlib 3.11.2 and Pillow 13.0.0. Provide pytest, the project's mjlab dependencies, Git and tar. Rendering uses EGL. Standalone TikZ and PGFPlots 1.18 are required to redraw the diagrams. From this directory run the following commands in order.

```sh
python3 scripts/verify_inputs.py
make check
make figures
make verify
```

The first command reads all listed inputs and reports changes. The inventory includes review materials beyond the minimum replay dependencies. Preserve a copy of the original register before changing experiments. The remaining commands replace generated files in this directory, including the manifest. No target launches training or a cloud job.

1. `check.sh` runs the 2099 CPU evaluation with common weights and seed 34043, then five focused test modules. The v0 run passed 48 tests. Two TorchScript deprecation warnings and a CUDA driver warning were recorded. No GPU rerun was attempted.
2. `legacy.sh` and `stance.sh` unpack historical code under `build/` using Git archive. They recreate the original scenes without switching the working tree.
3. `probe.py` compares the saved evaluation arrays and CSV, replays frozen actors, probes load margins and reconstructs one moving H8 trajectory. `reduce.py` derives tables from episode records, audits and training logs. `replay_models.py` recomputes 45 prediction cells and paired uncertainty. `manifest.py` records SHA-256 digests and the Git snapshot.
4. `gain.py` converts paired gains and errors to PGFPlots data. `render.py` uses genuine MuJoCo poses with a light gray-green checker floor, brighter lighting, a teal palm and orange tips. Changes affect visualization only. `plots.py` combines renders with vector plots. The seven Matplotlib panels have PDF and SVG versions. The remaining three figures have TeX and PDF versions. Raster imagery is confined to the simulation views.
5. After rebuilding, check the prose and captions against the regenerated values. Numerical assertions cover named comparisons. They do not rewrite author commentary when inputs change.

## Document design

The [LEAP hand report](https://brikmeza.web.app/assets/reports/supermimic-walking-leap-hand-report.pdf) informed the opening sequence, architecture overview, separation of evaluation conditions and technical appendices. Its keyboard clip metric does not transfer to this command-tracking protocol. Figure 1 therefore pairs the video frames with distance and load histories. Figures 6–9 separate state accuracy, gradient direction and gain under a common perturbation.

We compared [IEEE conference templates](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/), [ICRA guidance](https://www.ieee-ras.org/images/conferences/ICRA/2025/ICRA_2025_Call_for_Papers_Announcement.pdf), [CoRL author instructions](https://2026.corl.org/contributions/instruction-for-authors) and the [RSS author resources](https://roboticsconference.org/2026/information/cfp/). The bundled unmodified IEEEtran class comes from the [RSS 2026 LaTeX archive](https://roboticsconference.org/2026/docs/paper-template-latex.tar.gz). Its two columns and full-width floats accommodate the contact plots and equations. This technical report adds author attribution, pagination, numeric BibTeX references and extended appendices. It claims no conference submission or acceptance.

The seven source modules in `sections/` follow the order in `main.tex`. The evidence register identifies raw inputs and derived files by result. The supporting CSV files retain more precision than the printed tables.

## Distribution

Run `python3 scripts/package.py` after compilation to create `wuji-report-v0.zip`. Extract it into a new directory and run `sha256sum -c SHA256SUMS` there before rebuilding. The distribution checksum covers the supplied files. The input register separately covers the external research materials.
