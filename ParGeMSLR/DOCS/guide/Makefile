# make          build guide.pdf and copy it to ../Documentation.pdf
# make clean    remove the files of LaTeX
all: guide.pdf
	cp guide.pdf ../Documentation.pdf

guide.pdf: guide.tex $(filter-out guide.tex,$(wildcard *.tex)) references.bib $(wildcard examples/*) $(wildcard data-*.txt)
	latexmk -pdf -interaction=nonstopmode -halt-on-error guide.tex

clean:
	latexmk -C guide.tex
	rm -f guide.bbl

.PHONY: all clean
