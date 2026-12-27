.PHONY: all paper figures check verify clean
all: paper
paper:
	mkdir -p build
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build main.tex
	cp build/main.pdf main.pdf
figures:
	mkdir -p build
	python3 scripts/gain.py
	for x in model pipeline gain; do pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build figures/$$x.tex && cp build/$$x.pdf figures/ || exit 1; done
	bash scripts/run render.py
	bash scripts/run plots.py
	pdftoppm -singlefile -scale-to 1800 -png figures/overview.pdf figures/overview
check:
	bash scripts/check.sh
	bash scripts/legacy.sh
	bash scripts/stance.sh
	bash scripts/run probe.py
	bash scripts/run reduce.py
	bash scripts/run replay_models.py
	bash scripts/run manifest.py
verify: paper
	pdftoppm -scale-to 1300 -png main.pdf build/page
clean:
	latexmk -outdir=build -C main.tex
