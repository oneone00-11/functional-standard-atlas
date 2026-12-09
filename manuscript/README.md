# The manuscript's text

The text of the submission version of the manuscript "Rank-scale reliability ceilings for
benchmarking variant effect predictors against saturation genome editing", as the number
gate reads it (`atlas.number_gate`, `make check-manuscript`). The gate checks every number
in these two files against the pipeline's derived quantities
(`results/manuscript_summaries_v1.tsv` and `.json`), the two main tables and S1 Text's
tables, so that a reader can run it without the Word file.

| File | What it is |
|---|---|
| `manuscript.txt` | Taken from the assembled Word manuscript by `python -m atlas.manuscript_text`: the title and short title; every paragraph from Abstract to the reference list (the Acknowledgments included), with the figure legends and the tables' titles and notes where they stand; Tables 1 and 2 row by row; the descriptions of the supporting information. The title page's author lines and the reference list are not reproduced; one line gives the number of references. The rules (rule version 1) are in the module's docstring. |
| `s1_text.md` | The text of S1 Text, byte for byte from its title line to its end; its references carry the numbers of the main text. S1 Text itself is a PDF typeset from the same source. |
| `SOURCE.json` | The sha256 of the three files read (the Word manuscript, the text of S1 Text and its PDF) and of the two files written. |

The text is the author's and is released under CC BY 4.0, like the measurements' matrix
(LICENSE-DATA). To take it again from the source files:

    PYTHONPATH=src python -m atlas.manuscript_text --docx Manuscript.docx \
        --s1 S1_Text_text.md --s1-pdf S1_Text.pdf

or with the paths in `ATLAS_MANUSCRIPT_DOCX`, `ATLAS_S1_TEXT` and `ATLAS_S1_PDF`; the tests
compare the result with these files when the three are given.
