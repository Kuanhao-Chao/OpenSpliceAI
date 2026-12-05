"""Unit tests for openspliceai/variant/utils.py delta-score machinery.

These run the *real* PyTorch ``Annotator`` (built once from a packaged 80nt state_dict on
CPU) over the synthetic ``variant_inputs`` fixture (~12kb ref + custom TSV + SNV / deletion /
insertion / multi-allelic / multi-nucleotide VCF near pos 6000). Every expected value here was grounded by first
running the function on the fixture and observing the actual output (number of scores, field
counts, which mask fields zero out).
"""
import os

import pytest


# ---------------------------------------------------------------------------------------
# A module-scoped PyTorch Annotator built once over the variant_inputs fixture.
# Building it per-test would reload the checkpoint every time; the fixture is deterministic
# so a single shared instance is safe. We re-derive the fixture inside the (session) tmp so
# we don't depend on the function-scoped ``variant_inputs`` fixture for the shared object.
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pytorch_annotator(tmp_path_factory, repo_root):
    from tests.fixtures.synthetic import write_variant_inputs
    from openspliceai.variant.utils import Annotator

    state = repo_root / "models" / "openspliceai-honeybee" / "80nt" / "model_80nt_rs10.pt"
    if not state.exists():
        pytest.skip(f"packaged 80nt checkpoint not found: {state}")

    d = tmp_path_factory.mktemp("variant_ann")
    ref, ann, vcf = write_variant_inputs(d)
    annotator = Annotator(ref, ann, model_path=str(state), model_type="pytorch", CL=80)
    return annotator, ref, ann, vcf


def _records(vcf_path):
    import pysam
    return list(pysam.VariantFile(vcf_path))


def test_annotator_loads_single_pytorch_model(pytorch_annotator):
    annotator, *_ = pytorch_annotator
    assert annotator.keras is False
    assert len(annotator.models) == 1


def test_snv_yields_one_ten_field_score(pytorch_annotator):
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    snv = _records(vcf)[0]                     # chr_test 6000 C -> A
    assert snv.ref == "C" and snv.alts == ("A",)

    scores = get_delta_scores(snv, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 1
    fields = scores[0].split("|")
    assert len(fields) == 10
    assert fields[0] == "A"        # ALLELE
    assert fields[1] == "GENE1"    # SYMBOL


def test_deletion_yields_one_score(pytorch_annotator):
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    deletion = _records(vcf)[1]               # chr_test 6100 GC -> G
    assert len(deletion.ref) == 2 and len(deletion.alts[0]) == 1

    scores = get_delta_scores(deletion, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 1
    assert len(scores[0].split("|")) == 10


def test_insertion_yields_one_score(pytorch_annotator):
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    insertion = _records(vcf)[2]              # chr_test 6200 G -> GT
    assert len(insertion.ref) == 1 and len(insertion.alts[0]) == 2

    scores = get_delta_scores(insertion, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 1
    assert len(scores[0].split("|")) == 10


def test_multiallelic_yields_one_score_per_alt(pytorch_annotator):
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    multi = _records(vcf)[3]                  # chr_test 6300 C -> A,G
    assert len(multi.alts) == 2

    scores = get_delta_scores(multi, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 2
    # one score per alt, allele field carried through in order
    assert scores[0].split("|")[0] == "A"
    assert scores[1].split("|")[0] == "G"
    for s in scores:
        assert len(s.split("|")) == 10


def test_mask_zeroes_donor_loss_for_insertion(pytorch_annotator):
    """mask=1 zeroes the unannotated donor-loss (DS_DL) field that is nonzero unmasked.

    Grounded: for the insertion record the unmasked DS_DL is 0.35 and becomes 0.00 with mask=1,
    while the delta-position fields are unchanged.
    """
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    insertion = _records(vcf)[2]

    unmasked = get_delta_scores(insertion, annotator, dist_var=50, mask=0, flanking_size=80)
    masked = get_delta_scores(insertion, annotator, dist_var=50, mask=1, flanking_size=80)
    assert len(unmasked) == 1 and len(masked) == 1

    uf = unmasked[0].split("|")
    mf = masked[0].split("|")
    # DS_DL is field index 5 (ALLELE|SYMBOL|DS_AG|DS_AL|DS_DG|DS_DL|...)
    assert float(uf[5]) > 0.0           # nonzero unmasked donor-loss
    assert float(mf[5]) == 0.0          # masked away
    # delta positions (indices 6..9) are unaffected by masking
    assert uf[6:10] == mf[6:10]


def test_mask_runs_and_keeps_ten_fields_all_records(pytorch_annotator):
    """mask=1 still produces well-formed 10-field scores for every record."""
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    total = 0
    for rec in _records(vcf):
        scores = get_delta_scores(rec, annotator, dist_var=50, mask=1, flanking_size=80)
        for s in scores:
            assert len(s.split("|")) == 10
            total += 1
    # SNV(1) + del(1) + ins(1) + multiallelic(2) + 3 MNVs(1 each) + long deletion(1)
    # + long-MNV placeholder(1) == 10 annotations total
    assert total == 10


def test_ref_allele_longer_than_window_is_skipped(pytorch_annotator, tmp_path):
    """A record whose REF allele exceeds 2*dist_var is skipped -> [] (grounded)."""
    import pysam
    from pyfaidx import Fasta
    from openspliceai.variant.utils import get_delta_scores

    annotator, ref, ann, vcf = pytorch_annotator

    # Build a REF allele of length 120 (> 2*dist_var=100) that matches the reference at pos 6000.
    fa = Fasta(ref, sequence_always_upper=True)
    pos = 6000
    ref_allele = fa["chr_test"][pos - 1: pos - 1 + 120].seq
    assert len(ref_allele) == 120

    big_vcf = tmp_path / "big_ref.vcf"
    big_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr_test,length=14000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr_test\t{pos}\t.\t{ref_allele}\t{ref_allele[0]}\t.\t.\t.\n"
    )
    rec = next(iter(pysam.VariantFile(str(big_vcf))))
    assert len(rec.ref) > 2 * 50
    scores = get_delta_scores(rec, annotator, dist_var=50, mask=0, flanking_size=80)
    assert scores == []


def _aligned_windows(annotator, rec, dist_var, flank, ext, align=True):
    """Run the annotator's (single) model on the REF window and on the ALT window built by
    ``_alt_sequence(..., ext)``; return (y_ref, aligned y_alt or None, raw ALT output length)."""
    import torch

    from openspliceai.variant.utils import (
        _align_alt_scores, _alt_sequence, normalise_chrom, one_hot_encode,
    )

    cov = 2 * dist_var + 1
    wid = flank + cov
    _genes, _strands, idxs = annotator.get_name_and_strand(rec.chrom, rec.pos)
    chrom = normalise_chrom(rec.chrom, list(annotator.ref_fasta.keys())[0])
    seq = annotator.ref_fasta[chrom][rec.pos - wid // 2 - 1: rec.pos + wid // 2].seq
    dist_ann = annotator.get_pos_data(idxs[0], rec.pos)
    pad = [max(wid // 2 + dist_ann[0], 0), max(wid // 2 - dist_ann[1], 0)]
    x_ref = "N" * pad[0] + seq[pad[0]: wid - pad[1]] + "N" * pad[1]
    x_alt = _alt_sequence(x_ref, annotator, chrom, rec.pos, wid, dist_ann, len(rec.ref), rec.alts[0], ext)

    def run(x):
        t = torch.tensor(one_hot_encode(x)[None, :].transpose(0, 2, 1), dtype=torch.float32)
        with torch.no_grad():
            return annotator.models[0](t).permute(0, 2, 1).numpy()

    y_ref, y_alt = run(x_ref), run(x_alt)
    aligned = _align_alt_scores(y_alt, cov, len(rec.ref), len(rec.alts[0]), ext) if align else None
    return y_ref, aligned, y_alt.shape[1]


def test_long_deletion_is_scored_not_skipped(pytorch_annotator):
    """A deletion removing more than dist_var bases (fixture record [7]: 60->1 at dist_var=50)
    is scored into one numeric 10-field record (v0.0.8 pre-release skipped it; Illumina
    SpliceAI 1.3.1 and v0.0.7 scored it with zero-filled ALT scores)."""
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    rec = _records(vcf)[7]
    assert len(rec.ref) == 60 and len(rec.alts[0]) == 1

    scores = get_delta_scores(rec, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 1
    fields = scores[0].split("|")
    assert fields[:2] == [rec.alts[0], "GENE1"]
    for f in fields[2:6]:
        assert 0.0 <= float(f) <= 1.0
    for f in fields[6:10]:
        assert -50 <= int(f) <= 50


def test_long_mnv_gets_placeholder_not_dropped(pytorch_annotator):
    """An MNV too long to realign (fixture record [8]: 60->60 at dist_var=50) keeps the
    Illumina SpliceAI / v0.0.7 '.' placeholder instead of silently disappearing."""
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    rec = _records(vcf)[8]
    assert len(rec.ref) == 60 and len(rec.alts[0]) == 60

    scores = get_delta_scores(rec, annotator, dist_var=50, mask=0, flanking_size=80)
    assert scores == [f"{rec.alts[0]}|GENE1|.|.|.|.|.|.|.|."]


def test_long_deletion_alt_window_has_no_zero_filled_upstream_bases(pytorch_annotator):
    """Known-answer check of the long-deletion fix at the score-array level (60->1, dist_var=50).

    * The classic (Illumina) ALT window is too short: its output (cov - 59 = 42 positions)
      stops before the variant at index cov//2 = 50 -- the source of the zero-fill artifact.
    * The extended ALT window yields real probabilities for the anchor and every upstream
      position, zeros only for the deleted downstream span, and -- wherever the model's
      receptive field does not reach the deletion -- exactly the REF prediction.
    """
    import numpy as np

    annotator, ref, ann, vcf = pytorch_annotator
    rec = _records(vcf)[7]
    dist_var, flank = 50, 80
    cov = 2 * dist_var + 1
    del_len = len(rec.ref) - 1

    _y_ref, _unused, classic_len = _aligned_windows(annotator, rec, dist_var, flank, ext=0, align=False)
    assert classic_len == cov - del_len < cov // 2 + 1

    y_ref, y_alt, ext_len = _aligned_windows(annotator, rec, dist_var, flank, ext=del_len)
    assert ext_len == cov and y_alt.shape == (1, cov, 3)
    np.testing.assert_allclose(y_alt[0, : cov // 2 + 1].sum(axis=1), 1.0, atol=1e-4)
    assert not y_alt[0, cov // 2 + 1:].any()
    untouched = cov // 2 + 1 - flank // 2           # receptive field ends before the deletion
    np.testing.assert_allclose(y_alt[0, :untouched], y_ref[0, :untouched], atol=1e-6)


@pytest.mark.parametrize("del_len", [1, 25, 50])
def test_extended_alt_window_reproduces_classic_for_short_deletions(pytorch_annotator, tmp_path, del_len):
    """For deletions the classic construction handles (deleted length <= dist_var), building
    the ALT window with the long-deletion extension gives the same aligned scores. This pins the
    extension's flank fetch, N-masking and realignment to Illumina SpliceAI's construction."""
    import numpy as np
    import pysam

    annotator, ref, ann, vcf = pytorch_annotator
    pos = 7000
    ref_allele = annotator.ref_fasta["chr_test"][pos - 1: pos + del_len].seq.upper()
    path = tmp_path / "short_del.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr_test,length=14000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr_test\t{pos}\t.\t{ref_allele}\t{ref_allele[0]}\t.\t.\t.\n"
    )
    rec = next(iter(pysam.VariantFile(str(path))))

    _r, classic, _ = _aligned_windows(annotator, rec, 50, 80, ext=0)
    _r, extended, _ = _aligned_windows(annotator, rec, 50, 80, ext=del_len)
    assert classic.shape == extended.shape == (1, 101, 3)
    np.testing.assert_allclose(extended, classic, atol=1e-6)


# ---------------------------------------------------------------------------------------
# Multi-nucleotide variants (ref>1 AND alt>1). These used to be short-circuited to a
# "<alt>|<gene>|.|.|.|.|.|.|.|." placeholder; this branch scores them for real via the
# ``ref_len > 1 and alt_len > 1`` path in get_delta_scores. The fixture VCF supplies them as
# records [4] (2->2), [5] (3->2 delins) and [6] (2->3 delins).
# ---------------------------------------------------------------------------------------
def test_equal_length_mnv_is_scored_not_placeholder(pytorch_annotator):
    """A 2->2 MNV yields a real, fully numeric 10-field score (not a '.' placeholder).

    Pre-branch this returned ``<alt>|<gene>|.|.|.|.|.|.|.|.`` and every DS/DP field was '.';
    now the ``ref_len>1 and alt_len>1`` branch produces numbers, so float()/int() must parse.
    """
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    mnv = _records(vcf)[4]
    assert len(mnv.ref) == 2 and len(mnv.alts[0]) == 2

    scores = get_delta_scores(mnv, annotator, dist_var=50, mask=0, flanking_size=80)
    assert len(scores) == 1
    fields = scores[0].split("|")
    assert len(fields) == 10
    assert fields[0] == mnv.alts[0]         # ALLELE
    assert fields[1] == "GENE1"             # SYMBOL
    # DS_AG/DS_AL/DS_DG/DS_DL parse as floats (would be '.' under the old placeholder path)
    for f in fields[2:6]:
        assert f != "."
        float(f)
    # DP_AG/DP_AL/DP_DG/DP_DL parse as ints
    for f in fields[6:10]:
        int(f)


def test_delins_unequal_lengths_both_gt_one(pytorch_annotator):
    """MNVs where ref and alt lengths differ but both exceed 1 (delins) are scored without
    error. This exercises the zero-block sizing (``ref_len-1``) in the MNV branch, which only
    matters when ref_len != alt_len. Records [5] (3->2) and [6] (2->3) cover both directions.
    """
    from openspliceai.variant.utils import get_delta_scores
    annotator, ref, ann, vcf = pytorch_annotator
    recs = _records(vcf)

    for idx, (rl, al) in [(5, (3, 2)), (6, (2, 3))]:
        rec = recs[idx]
        assert len(rec.ref) == rl and len(rec.alts[0]) == al

        scores = get_delta_scores(rec, annotator, dist_var=50, mask=0, flanking_size=80)
        assert len(scores) == 1, idx
        fields = scores[0].split("|")
        assert len(fields) == 10, idx
        assert fields[0] == rec.alts[0]
        for f in fields[2:6]:
            assert f != "."
            float(f)
        for f in fields[6:10]:
            int(f)


def test_get_name_and_strand_finds_overlapping_gene(pytorch_annotator):
    """GENE1 (chr_test, +) overlaps pos 6000; a far-off position returns no genes."""
    annotator, *_ = pytorch_annotator
    genes, strands, idxs = annotator.get_name_and_strand("chr_test", 6000)
    assert list(genes) == ["GENE1"]
    assert list(strands) == ["+"]
    assert len(idxs) == 1

    # pos 1 is upstream of TX_START (1000 after +1) -> no overlap
    g2, s2, i2 = annotator.get_name_and_strand("chr_test", 1)
    assert len(g2) == 0 and len(s2) == 0 and len(i2) == 0


def test_get_pos_data_distances(pytorch_annotator):
    """get_pos_data returns (dist_tx_start, dist_tx_end, dist_exon_bdry).

    Grounded: tx_starts[idx]=1000 (table value 999 + 1), tx_ends[idx]=9000, and pos 6000 sits
    exactly on the exon boundary at 6000 (table EXON_START 5999 + 1).
    """
    annotator, *_ = pytorch_annotator
    _, _, idxs = annotator.get_name_and_strand("chr_test", 6000)
    idx = idxs[0]
    dist_tx_start, dist_tx_end, dist_exon_bdry = annotator.get_pos_data(idx, 6000)

    assert annotator.tx_starts[idx] == 1000
    assert annotator.tx_ends[idx] == 9000
    assert dist_tx_start == 1000 - 6000          # -5000
    assert dist_tx_end == 9000 - 6000            # 3000
    assert dist_exon_bdry == 0                   # pos 6000 is on the exon boundary


def test_resolve_builtin_annotation_exists():
    from openspliceai.variant.utils import _resolve_builtin_annotation
    for name in ("grch37", "grch38"):
        path = _resolve_builtin_annotation(name)
        assert os.path.exists(path), f"packaged annotation missing: {path}"


def test_annotator_accepts_custom_tsv(pytorch_annotator):
    """Constructing the Annotator from the custom TSV fixture parses the gene table fields."""
    annotator, ref, ann, vcf = pytorch_annotator
    # the custom TSV defined exactly one gene, GENE1 on chr_test
    assert "GENE1" in list(annotator.genes)
    assert "chr_test" in list(annotator.chroms)
    assert "+" in list(annotator.strands)
