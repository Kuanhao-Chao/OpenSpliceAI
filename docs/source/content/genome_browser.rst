Human genome browser
====================

The OpenSpliceAI genome browser is hosted by the Center for Computational Biology at
Johns Hopkins University:

`Open the genome browser <https://ccb.jhu.edu/openspliceai/genome/>`_

It shows precomputed splice-site predictions for 3.3 billion single-nucleotide variants in
GRCh38.p14 genic sequence, from two OpenSpliceAI models alongside the original SpliceAI scores.
Search for a gene, a region such as ``chr7:117587714-117587858``, or a variant such as
``chr7:117587738:G>A``. The page also has the data downloads.

Reading the scores
------------------

* **DS_AG / DS_AL:** predicted gain / loss of a splice acceptor site.
* **DS_DG / DS_DL:** predicted gain / loss of a splice donor site.
* **Delta score (DS):** from 0 to 1. For each event, the largest predicted change in splice-site
  probability within 50 bp of the variant, after masking.
* **Delta position (DP):** a signed offset in base pairs. Add it to the GRCh38 variant position to
  get the affected site, on either strand.
* **Seed A (r10) and Seed B (r13):** two separately trained models, shown individually.

A zero is a recorded score. It can mean no predicted change, rounding or masking. White cells in the
allele heatmap have no score at all. The browser page explains masking, the SpliceAI comparison and
the data sources in more detail.
