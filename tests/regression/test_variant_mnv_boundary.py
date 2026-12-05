"""Regression lock for the exact ref-length boundaries of MNV / deletion scoring (dist_var = 50).

``cov = 2*dist_var + 1`` (so ``cov // 2 == dist_var``).

* MNVs/delins (ref>1 AND alt>1): the max-block realignment stays cov-length only while
  ``ref_len <= dist_var + 1``. A **51-mer** REF MNV is scored into a full numeric record; a
  **52-mer** keeps the Illumina SpliceAI / OpenSpliceAI <= 0.0.7 ``.`` placeholder (it was
  silently dropped in the v0.0.8 pre-release).
* Deletions: a deleted length ``<= dist_var`` (REF **51-mer**) uses the classic SpliceAI window;
  a longer one (REF **52-mer**) is scored on an extended, full-width ALT window. Both yield a
  numeric record. REF longer than ``2*dist_var`` (**101-mer**) is skipped, as in Illumina SpliceAI.
* The batched path returns exactly what the sequential path returns for all of these.
"""
import os

import pytest

_NXT = {"A": "C", "C": "G", "G": "T", "T": "A", "N": "N"}


def _mut(s):
    """Every base changed to a guaranteed-different one (so the whole span is an MNV)."""
    return "".join(_NXT[b] for b in s)


@pytest.fixture(scope="module")
def boundary_annotator(tmp_path_factory, repo_root):
    """A real PyTorch Annotator (packaged 80nt checkpoint, CPU) over the variant_inputs fixture.

    Mirrors the shared fixture in tests/unit/test_variant_delta.py; kept local so this
    regression file is self-contained.
    """
    from openspliceai.variant.utils import Annotator
    from tests.fixtures.synthetic import write_variant_inputs

    state = repo_root / "models" / "openspliceai-honeybee" / "80nt" / "model_80nt_rs10.pt"
    if not state.exists():
        pytest.skip(f"packaged 80nt checkpoint not found: {state}")

    d = tmp_path_factory.mktemp("variant_boundary_ann")
    ref, ann, _vcf = write_variant_inputs(d)
    return Annotator(ref, ann, model_path=str(state), model_type="pytorch", CL=80)


def _write_single_record_vcf(path, chrom, pos, ref, alt):
    with open(path, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write(f"##contig=<ID={chrom},length=14000>\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        fh.write(f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\t.\t.\n")


def _record(annotator, tmp_path, ref_len, kind):
    import pysam

    pos = 7000  # inside GENE1 (chr_test:1000-9000), far from the chromosome ends
    ref_allele = annotator.ref_fasta["chr_test"][pos - 1: pos - 1 + ref_len].seq.upper()
    alt_allele = _mut(ref_allele) if kind == "mnv" else ref_allele[0]
    assert len(ref_allele) == ref_len
    vpath = os.path.join(str(tmp_path), f"boundary_{kind}_{ref_len}.vcf")
    _write_single_record_vcf(vpath, "chr_test", pos, ref_allele, alt_allele)
    return next(iter(pysam.VariantFile(vpath))), alt_allele


def _assert_numeric(scores, alt_allele):
    assert len(scores) == 1
    fields = scores[0].split("|")
    assert len(fields) == 10
    assert fields[0] == alt_allele and fields[1] == "GENE1"
    for f in fields[2:6]:  # DS_AG/DS_AL/DS_DG/DS_DL parse as floats (not '.')
        assert f != "."
        float(f)
    for f in fields[6:10]:  # DP_AG/DP_AL/DP_DG/DP_DL parse as ints
        int(f)


@pytest.mark.parametrize("kind,ref_len,expect", [
    ("mnv", 51, "numeric"),
    ("mnv", 52, "placeholder"),
    ("del", 51, "numeric"),
    ("del", 52, "numeric"),
    ("del", 101, "skipped"),
])
def test_ref_length_boundaries(boundary_annotator, tmp_path, kind, ref_len, expect):
    from openspliceai.variant.utils import get_delta_scores, get_delta_scores_batched

    dist_var = 50
    rec, alt_allele = _record(boundary_annotator, tmp_path, ref_len, kind)
    scores = get_delta_scores(rec, boundary_annotator, dist_var=dist_var, mask=0, flanking_size=80)

    if expect == "numeric":
        _assert_numeric(scores, alt_allele)
    elif expect == "placeholder":
        assert scores == [f"{alt_allele}|GENE1|.|.|.|.|.|.|.|."]
    else:
        assert scores == []

    batched = get_delta_scores_batched([rec], boundary_annotator, dist_var=dist_var, mask=0,
                                       flanking_size=80, batch_size=4)
    assert batched == [scores]
