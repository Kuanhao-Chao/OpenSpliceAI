"""Numerical-equivalence regression: OpenSpliceAI `variant --model-type keras` must reproduce the
ORIGINAL Illumina ``spliceai`` tool exactly on every variant class SpliceAI 1.3.1 scores correctly,
since both run byte-identical Keras weights through the same delta-score algorithm.

This is the fast, in-process regression lock for the keystone validation result. The definitive
study (real genes, high scores, mask x distance grid) is in validation/VALIDATION_REPORT.md; here
we drive both tools' ``get_delta_scores`` over the synthetic fixture and compare EVERY record:

1. Exact string equality (all 10 fields) on SNVs, insertions, deletions whose deleted length is
   ``<= dist``, multi-allelic records, records skipped by both tools, and MNVs/delins too long to
   realign (``len(ref) > dist + 1``), for which both tools emit the ``.|.|.|.`` placeholder.
2. The two intentional, documented v0.0.8 differences -- and nothing else:
   - MNVs/delins with ``len(ref) <= dist + 1`` are scored numerically by OpenSpliceAI where
     Illumina ``spliceai`` 1.3.1 emits ``.|.|.|.`` placeholders.
   - Deletions whose deleted length exceeds ``dist`` are scored on a full-width ALT window by
     OpenSpliceAI; Illumina 1.3.1 zero-fills the ALT scores of still-present bases there, so the
     two legitimately differ. Both must still emit a well-formed numeric record.
3. Exact per-distance counts of each class, so a silently dropped record fails the test.

Equivalence holds ONLY at flanking_size=10000, because original SpliceAI hardcodes wid = 10000 + cov.

Marked ``keras``+``slow``: auto-skips when TensorFlow is absent; also skips if the bundled weights or
the original ``spliceai`` package are unavailable.
"""
import pytest

pytestmark = [pytest.mark.keras, pytest.mark.slow, pytest.mark.integration]

PLACEHOLDER = "|.|.|.|.|.|.|.|."

# Expected class counts for tests/fixtures/synthetic.py::write_variant_inputs (14 kb contig):
#   exact     : SNV, 2-bp deletion, insertion, 2 multi-allelic annotations (+ the 60->1 deletion
#               at dist=500, where its deleted length 59 <= dist)
#   mnv       : MNVs/delins scored by OpenSpliceAI, placeholder in Illumina
#               (2->2, 3->2, 2->3; + the 60->60 MNV at dist=500)
#   long_del  : the 60->1 deletion at dist=50 (deleted length 59 > 50)
#   placeholder: the 60->60 MNV at dist=50 (ref 60 > dist+1) -- placeholder in BOTH tools
EXPECTED = {
    50: {"exact": 5, "mnv": 3, "long_del": 1, "placeholder": 1},
    500: {"exact": 6, "mnv": 4, "long_del": 0, "placeholder": 0},
}


def _orig_get_delta(rec, ann, dist, mask):
    from spliceai.utils import get_delta_scores
    return list(get_delta_scores(rec, ann, dist, mask))


def _assert_valid_numeric_scores(scores, dist):
    assert scores, "expected non-empty numeric OpenSpliceAI scores"
    for entry in scores:
        fields = entry.split("|")
        assert len(fields) == 10, f"expected 10 pipe-separated fields, got {entry!r}"
        for raw in fields[2:6]:
            val = float(raw)
            assert 0.0 <= val <= 1.0, f"delta score out of [0, 1]: {entry!r}"
        for raw in fields[6:10]:
            pos = int(raw)
            assert -dist <= pos <= dist, f"delta position out of [-{dist}, {dist}]: {entry!r}"


@pytest.mark.parametrize("dist,mask", [(50, 0), (50, 1), (500, 0)])
def test_keras_matches_original_spliceai(variant_inputs, repo_root, dist, mask):
    pytest.importorskip("spliceai")                     # original Illumina tool
    pytest.importorskip("spliceai.utils")
    import pysam

    model_dir = repo_root / "models" / "spliceai" / "SpliceAI_models_release"
    if not (model_dir / "spliceai1.h5").exists():
        pytest.skip("bundled SpliceAI Keras weights not found")

    ref, ann, vcf = variant_inputs

    # original spliceai annotator
    try:
        from spliceai.utils import Annotator as OrigAnnotator
        orig_ann = OrigAnnotator(ref, ann)
    except Exception as e:
        pytest.skip(f"original spliceai Annotator unavailable: {e}")

    # OpenSpliceAI keras annotator over the SAME 5 bundled weights + SAME annotation
    from openspliceai.variant.utils import Annotator as OSAnnotator, get_delta_scores
    os_ann = OSAnnotator(ref, ann, model_path=str(model_dir), model_type="keras", CL=10000)

    counts = {"exact": 0, "mnv": 0, "long_del": 0, "placeholder": 0}
    for rec in pysam.VariantFile(vcf):
        orig = _orig_get_delta(rec, orig_ann, dist, mask)
        os_scores = list(get_delta_scores(rec, os_ann, dist, mask, flanking_size=10000, precision=2))
        where = f"{rec.chrom}:{rec.pos} {rec.ref}->{rec.alts}"
        ref_len = len(rec.ref)
        is_mnv = ref_len > 1 and all(len(a) > 1 for a in rec.alts)
        is_long_del = ref_len > 1 and all(len(a) == 1 for a in rec.alts) and ref_len - 1 > dist

        if is_mnv and ref_len <= dist + 1:
            # Illumina 1.3.1 emits placeholders; OpenSpliceAI v0.0.8 scores MNVs/delins.
            assert orig and all(e.endswith(PLACEHOLDER) for e in orig), f"{where}: {orig}"
            _assert_valid_numeric_scores(os_scores, dist)
            assert [e.split("|")[:2] for e in os_scores] == [e.split("|")[:2] for e in orig]
            counts["mnv"] += len(os_scores)
        elif is_long_del:
            # Both tools score it; OpenSpliceAI on a full-width ALT window (Illumina zero-fills).
            _assert_valid_numeric_scores(orig, dist)
            _assert_valid_numeric_scores(os_scores, dist)
            assert [e.split("|")[:2] for e in os_scores] == [e.split("|")[:2] for e in orig]
            counts["long_del"] += len(os_scores)
        else:
            assert os_scores == orig, (
                f"mismatch at {where}\n  original     : {orig}\n  openspliceai : {os_scores}"
            )
            if os_scores and all(e.endswith(PLACEHOLDER) for e in os_scores):
                counts["placeholder"] += len(os_scores)
            else:
                counts["exact"] += len(os_scores)

    assert counts == EXPECTED[dist], counts
