# Documentation-stripped corpus ablation

## Why run this experiment?

The first benchmark produced nDCG@10 values above 0.98 for all four retrievers. A manual and normalized-text audit found each of the 200 natural-language queries inside its labeled source function, including 198 matches in parsed docstrings. A code-search comparison built on that much overlap can reward matching the explanation rather than understanding the implementation.

We therefore created a second **indexed-document condition** with docstrings and comments removed. The 200 queries, 200 relevance labels, and 10,000 source identifiers remain unchanged. The original corpus remains available as a separate condition; the two collections must not be mixed.

## Transformation procedure

The implementation is in `src/codesearchbench/data/code_only.py` and `src/codesearchbench/data/build_code_only.py`.

- For parsable Python, use the AST to identify docstrings, replace required suite bodies with `pass` where appropriate, and remove comments using tokenization. Executable string literals are not treated as documentation.
- Some source functions contain Python 2 syntax that the current interpreter cannot parse. The **v2** transformation applies a conservative token-based fallback to recover certain leading function docstrings from those records.
- Record transformation status and counts in the generated manifest/report. Do not silently drop failing documents or change source IDs.

## Audit: v1 versus v2

| Measure | Initial v1 | Final indexed v2 |
|---|---:|---:|
| Total source functions | 10,000 | 10,000 |
| AST transformed | 9,931 | 9,931 |
| Legacy token fallback | Not used | 66 |
| Unparsed / retained | 69 | **3** |
| Docstrings removed | 10,043 | **10,109** |
| Comments removed | 11,721 | **11,721** |
| Exact normalized query containment in labeled source | 1/200 | **0/200** |

The three remaining unparsed files are legacy-Python **distractors**, not labeled relevant documents. In the labeled set, 199 documents used AST transformation and one used token fallback. The v2 indexed corpus is `datasets/processed/coir-python-codeonly-v2-10k/`.

The v1 report is retained as an intermediate audit, not as the corpus used in the final evaluation. A manually reviewed sample of the fallback transformations showed expected docstring replacement and comment removal, but it is not a formal semantic-equivalence proof.

## Example

One known relevant implementation, source ID `q277506`, used legacy `raise Exception, ...` syntax. It originally began with a docstring describing how to read a GET array; the token fallback removed that docstring and inserted `pass` while leaving the legacy executable code in place. This resolved the last exact query-content match among the 200 known relevant implementations.

## Integrity and limits

The code-only corpus hash is `977c7ab07ed606f2fb413fe4b65801afae3d0d56b856fde94e8e17fc3d4e2ec3`. The query and qrels hashes are identical between conditions. See [reproducibility.md](reproducibility.md) for all fingerprints.

The procedure is a **documentation-stripping ablation**, not a new test set with independently authored queries. Identifier names, signatures, string literals used by the program, imported library names, and other semantic hints remain. Even where a source file is transformed successfully, token/AST rewriting may affect formatting and is not a guarantee of executable equivalence for legacy or nonstandard Python.

The ablation reduced exact query containment to zero; it did **not** prove the remaining code is free of all lexical overlap. Quality measurements and caveats are in [results.md](results.md).
