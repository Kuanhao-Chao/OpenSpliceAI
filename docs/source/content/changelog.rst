
|

Changelog
===========

v0.0.8 (2026-12-05)
-------------------

**New features**

- ``transfer``: added a suite of **catastrophic-forgetting mitigations** for fine-tuning on
  narrow datasets (all optional and off by default; with none of them set, ``transfer`` trains
  exactly as in v0.0.7):

  - ``--weight-decay`` exposes the AdamW weight decay (default ``0.01``, the previous implicit
    value); set ``0`` to stop decaying pretrained weights toward zero. ``--l2sp`` instead
    regularizes the trainable weights toward the frozen teacher's (pretrained) weights; it only
    takes effect together with ``--distill-weight`` and warns otherwise.
  - ``--rehearsal-dataset`` / ``--rehearsal-shards`` interleave real genomic shards
    (experience replay) into training.
  - ``--distill-weight`` / ``--distill-teacher`` / ``--distill-shards`` /
    ``--distill-batch-size`` add a knowledge-distillation (Learning-without-Forgetting) loss
    against a frozen teacher on genomic anchor windows — no genomic labels required.
    ``--distill-batch-size`` must be ``-1`` or at least 2.
  - ``--genomic-eval-dataset`` logs a per-epoch **forgetting curve** (donor/acceptor AUPRC +
    top-k) under ``LOG/GENOMIC/`` so you can pick the checkpoint on the gain-vs-retention front.

  See the ``transfer`` docs ("Mitigating catastrophic forgetting") and
  ``examples/transfer/transfer_forgetting_cmd.sh``.

- ``variant``: **multi-nucleotide variants (MNVs / delins)** — records where REF and ALT are
  both multiple bases — are now scored instead of emitting the ``.|.|.|.`` placeholder, as long
  as REF is at most ``--distance + 1`` bases (51 bp at the default ``-D 50``); longer ones keep
  the placeholder (`#18 <https://github.com/Kuanhao-Chao/OpenSpliceAI/pull/18>`_, thanks to
  @bpow). The realignment follows the ``bw2/SpliceAI`` scheme; see the note on wide windows in
  "Scoring custom sequences" in the ``variant`` docs, which also shows how to score
  reference-anchored multi-variant windows and fully synthetic sequences.

- ``variant``: **long deletions are scored correctly.** When a deletion removes more than
  ``--distance`` bases, the ALT model output used to stop before the variant and the missing
  positions were zero-filled (inherited from the original SpliceAI 1.3.1), inflating loss scores.
  These deletions are now scored on a full-width ALT window. All other variant classes give
  exactly the same scores as v0.0.7; records with REF longer than ``2 × --distance`` are still
  skipped, as in SpliceAI.

- ``variant``: **atomic, validated VCF output and mixed-contig support.** Regular-file outputs
  (plain ``.vcf`` or BGZF ``.vcf.gz`` / ``.bgz``) are written to a sibling temporary file,
  structurally checked (header, newline termination, record count, numeric score/position
  fields), flushed to disk and atomically renamed into place, so an interrupted or failed run
  never leaves a partial file or overwrites a previous good output. ``SIGTERM``, ``SIGXCPU``
  and ``SIGHUP`` remove the temporary file and exit with status ``128 + signal``. A symlinked
  output path is written through (the link is kept); ``-``, ``/dev/*``, ``/proc/*`` and FIFOs
  are written directly. Reference contigs are declared in the output header automatically and
  records on contigs without gene annotation (e.g. alt/patch contigs) pass through unchanged.

- ``variant``: new environment variables for the batched GPU path: ``OSAI_DETERMINISTIC=1``
  gives run-to-run identical output (with ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` on CUDA), and
  ``OSAI_CUDNN_BENCH`` / ``OSAI_TF32`` (default ``1``) control cuDNN autotuning and TF32.
  All three accept only ``0`` or ``1`` and are restored after the call.

- **Human OpenSpliceAI Genome Browser** (released on the documentation site since v0.0.7): an
  interactive IGV.js 3.8.9 browser with aligned exact-score panels, hosted at
  ``https://khchao.com/OpenSpliceAI/genome/``. It is part of the docs, not of the Python package.

**Behavior changes**

- ``predict`` / ``variant``: a model **directory** is an ensemble, and every ``.pt``/``.pth``
  file in it must load. A corrupt file, a checkpoint trained with a different flanking size, or a
  non-model file (e.g. ``temperature.pt``) now aborts the run with exit status 1 and names the
  file; v0.0.7 skipped such files with a warning and scored with the remaining models.
  ``variant`` now also picks up ``.pth`` files in model directories.
- ``create-data --biotype non-coding`` now writes ``datafile_{train,test}.h5`` /
  ``dataset_{train,test}.h5`` like the other biotypes (v0.0.7 looked for ``*_ncRNA.h5`` files
  that were never written and failed). An existing legacy ``*_ncRNA.h5`` file is only used when
  the new file is absent.
- ``calibrate``: the ``bin_counts`` array in ``calibration_data_*.npz`` now has one entry per
  occupied bin, aligned with ``prob_true`` / ``prob_pred`` (v0.0.7 stored all 30 bins and
  dropped probabilities equal to 1.0), and the ``*_calibrated_*.npz`` files store the calibrated
  counts.

**Bug fixes**

- CLI: ``openspliceai`` and ``openspliceai --help`` no longer import the full dependency stack.
  Each subcommand's heavy dependencies (torch, pandas, scikit-learn, biopython, pysam, ...) are
  imported only when that subcommand runs, so an import failure in one transitive dependency
  (for example a package built against a different numpy major version) no longer breaks the
  whole CLI.
- ``predict``: ``--predict-all`` crashed in ``generate_bed`` when the intermediate files were
  PyTorch ``.pt`` tensors (inputs below a raised ``--hdf-threshold``), and crashed while writing
  ``predict.h5`` on recent PyTorch releases (``tuple + torch.Size`` now returns a ``torch.Size``);
  both fixed. Checkpoints load with ``weights_only=True``
  in a deterministic (sorted) order, and a bare ``exit()`` (exit status 0) on load errors is now
  ``SystemExit(1)``.
- ``variant``: bare ``exit()`` calls (exit status 0) on model-loading errors are now
  ``SystemExit(1)``; checkpoints load with ``weights_only=True``.
- ``calibrate``: the confidence band of the calibrated curve used the uncalibrated bin counts;
  fixed. ``compute_calibration_curve`` no longer drops probabilities equal to 1.0 and its bin
  edges now match ``sklearn.calibration.calibration_curve`` for both strategies.
  ``ModelWithTemperature.temperature_scale`` accepts 3-D ``(batch, classes, length)`` logits;
  the temperature follows the model's device instead of assuming CUDA; the deprecated
  ``ReduceLROnPlateau(verbose=...)`` argument is no longer passed. An empty
  calibration split or a malformed/non-finite ``temperature.pt`` raises a clear ``ValueError``,
  and HDF5 files are closed on error.
- ``create-data``: ``--biotype all`` crashed with ``UnboundLocalError``; fixed. ``verify_h5``
  skips (with a warning) splits that contain no genes instead of crashing.
  ``--remove-paralogs`` no longer leaks its temporary FASTA file or divides by zero on an empty
  split.
- ``train`` / ``transfer``: HDF5 dataset handles are closed on error (including files opened
  for the forgetting mitigations), and checkpoints load with ``weights_only=True``.

**Dependencies**

- Minimum versions are unchanged from v0.0.7 (``numpy>=1.24.4``, ``torch>=2.2.1``,
  ``pandas>=1.5.3``, ...). OpenSpliceAI runs on both numpy 1.x and numpy 2.x / pandas 3.x
  stacks; see the installation notes on keeping compiled packages consistent when an
  environment moves to numpy 2.

v0.0.7 (2026-06-23)
-------------------

**New features**

- ``variant``: added ``--batch-size``/``-b`` to enable **batched inference** on PyTorch
  models. With ``--batch-size > 1`` the subcommand buffers records and scores their
  reference/alternate windows in batched forward passes (deduplicating the shared reference
  window across a position's alternate alleles), for large speedups on many-variant VCFs.
  The default (``1``) preserves the exact original per-variant path bit-for-bit. Two optional
  environment knobs tune throughput: ``OSAI_CUDNN_BENCH`` (cuDNN autotuning) and ``OSAI_TF32``
  (A100 TF32 fast path; set ``OSAI_TF32=0`` for bit-reproducible output).
- ``predict``: added ``--gene-flank``. With ``-a/--annotation``, it includes real genomic
  flanking sequence on each side of every extracted gene so the model sees true context
  instead of ``N`` padding at gene boundaries (default ``-1`` uses ``flanking_size/2``; set
  ``0`` for the legacy bare-gene-body behavior). ``predict`` now also warns when an input
  sequence is shorter than the model's required context and clarifies strand handling when no
  annotation is supplied (closes
  #16).

**Packaging & distribution**

- OpenSpliceAI is now installable from **Bioconda**:
  ``conda install -c conda-forge -c bioconda openspliceai``.
- Corrected the conda recipe to **GPL-3.0** built from the PyPI source tarball + checksum
  (it previously declared ``MIT`` and built from a git tag), and added GPLv3 license metadata
  and trove classifiers to ``setup.py``.
- Pruned three unused dependencies (``torchaudio``, ``torchvision``, ``matplotlib-inline``)
  from ``install_requires``.
- Added a regression test locking the new batched ``variant`` path to produce delta scores
  identical to the per-variant path (SNV / deletion / insertion / multi-allelic).

**Bug fixes**

- ``variant``: the reference one-hot encoder now folds every non-ACGT base (``N``, IUPAC
  ambiguity codes, gaps) to the all-zero row, matching its documented contract — previously
  only a literal ``N`` was handled and other characters were silently miscoded. ACGTN
  reference sequence is encoded bit-identically, so real-genome scores are unchanged.
- ``predict``: fixed a crash in the ``neg_strands`` reverse-complement path of
  ``get_sequences`` (it called a sequence-object method on a plain string).

**Testing & quality**

- Greatly expanded the pytest suite (now ~300 tests) to **~96% line coverage** of the packaged
  pipeline, including characterization tests that lock the cross-subcommand hyperparameter
  table, encode↔decode round-trips, and batched-vs-sequential variant equivalence.
- Added a one-command, reproducible test entrypoint (``Makefile``: ``make test`` / ``test-all``
  / ``coverage`` / ``lint``) with a coverage-floor **gate** (``--cov-fail-under``), a
  ``tests/README.md`` describing the taxonomy and coverage policy, and ``KNOWN_ISSUES.md``
  references to each locking test.

v0.0.6 (2026-06-13)
-------------------

**Validation**

- Audited the ``predict`` and ``variant`` subcommands step by step (see ``validation/``).
  ``variant --model-type keras --flanking-size 10000`` reproduces the original Illumina
  ``spliceai`` tool **exactly** (every delta score and position, across a mask/distance grid),
  and ``predict`` coordinates were verified correct on both strands.

**Bug fixes**

- Fixed a crash in the ``calibrate`` subcommand so it now runs end-to-end (fits a temperature,
  reports ECE/NLL/Brier, and writes calibration plots and ``temperature.pt``/``.txt``).
- Fixed ``predict`` checkpoint (``.pt``) path handling when loading a single model file.
- Fixed the ``variant`` built-in annotation paths: the ``grch37``/``grch38`` tables now **ship
  inside the package** (``openspliceai/variant/annotations/{grch37,grch38}.txt``) and are
  resolved via ``importlib.resources``, so they work regardless of the current working
  directory or install location.
- Fixed layer freezing in the ``transfer`` subcommand.
- Restricted and validated ``--flanking-size`` to ``{80, 400, 2000, 10000}`` across all
  subcommands, and hardened ``predict`` to raise on an unsupported value instead of silently
  defaulting to the 80 nt schedule.
- Fixed a crash in ``variant`` when ``--output-vcf`` was a bare filename (empty directory name).
- Fixed a path-handling bug in the ``--remove-paralogs`` (paralog removal) flow of
  ``create-data`` (the datafile/removed-paralog paths now use ``os.path.join``, so an
  ``--output-dir`` without a trailing slash works).
- Fixed a crash in ``create-data --verify-h5`` on small datasets: the verification step
  hardcoded a chunk index (``X3``) and raised ``KeyError`` for datasets with fewer than four
  chunks; it now visualizes the last available chunk.

**Packaging, testing & tooling**

- Stopped shipping the top-level ``tests`` package in the built wheel
  (``find_packages(include=['openspliceai', 'openspliceai.*'])``).
- Added a ``pytest`` test suite (~143 tests) under ``tests/`` (``unit``, ``integration``,
  ``regression``, ``equivalence`` layers with shared synthetic fixtures), designed to run
  CPU-only and cover every subcommand end-to-end — including a keras-vs-original-SpliceAI
  equivalence regression and predict/variant invariants.
- Added ``ruff`` linting (``ruff.toml``), ``pre-commit`` hooks (``.pre-commit-config.yaml``),
  and coverage configuration (``.coveragerc``), plus a ``dev`` install extra
  (``pip install -e '.[dev]'``). See :ref:`development_and_testing` for details.
- Condensed the README "Development & Testing" section.

Initial release
---------------

- Initial release of OpenSpliceAI, distributed on `PyPI
  <https://pypi.org/project/openspliceai/>`_ and `GitHub
  <https://github.com/Kuanhao-Chao/OpenSpliceAI>`_.
- Released via the documentation (https://khchao.com/OpenSpliceAI) and the paper
  (https://doi.org/10.7554/eLife.107454).


|
|
|
|
|



.. image:: ../_images/jhu-logo-dark.png
   :alt: My Logo
   :class: logo, header-image only-light
   :align: center

.. image:: ../_images/jhu-logo-white.png
   :alt: My Logo
   :class: logo, header-image only-dark
   :align: center

