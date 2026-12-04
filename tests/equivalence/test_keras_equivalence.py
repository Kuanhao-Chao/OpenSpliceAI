"""Numerical-equivalence regression: OpenSpliceAI `variant --model-type keras` must reproduce the
ORIGINAL Illumina ``spliceai`` tool exactly on every variant class supported by SpliceAI 1.3.1,
since both run byte-identical Keras weights through the same delta-score algorithm.

This is the fast, in-process regression lock for the keystone validation result. The definitive
study (real genes, high scores, mask x distance grid, all exact) is in validation/VALIDATION_REPORT.md;
here we drive both tools' ``get_delta_scores`` over the synthetic fixture and assert:

1. Exact string equality (all 10 fields) on every SNV, deletion, insertion, and multi-allelic
   variant within ``len(ref) <= dist + 1`` (including the 60-bp deletion when ``dist=500``).
2. Intentional v0.0.8 improvements on the Keras backend:
   - MNVs / delins (``len(ref) > 1 and len(alt) > 1`` within ``len(ref) <= dist + 1``) are
     scored numerically by OpenSpliceAI where Illumina ``spliceai`` 1.3.1 emits ``.|.|.|.``
     placeholders.
   - Reshape-gap records (``len(ref) > dist + 1``) are cleanly skipped by OpenSpliceAI instead
     of triggering Illumina ``spliceai`` 1.3.1's score-realignment overflow/empty-slice bug.

Equivalence holds ONLY at flanking_size=10000, because original SpliceAI hardcodes wid = 10000 + cov.

Marked ``keras``+``slow``: auto-skips when TensorFlow is absent; also skips if the bundled weights or
the original ``spliceai`` package are unavailable.
"""
import pytest

pytestmark = [pytest.mark.keras, pytest.mark.slow, pytest.mark.integration]


def _orig_get_delta(rec, ann, dist, mask):
    from spliceai.utils import get_delta_scores
    return list(get_delta_scores(rec, ann, dist, mask))


def _assert_valid_numeric_scores(scores, dist):
    assert scores, "expected non-empty numeric OpenSpliceAI scores for MNV"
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

    n_compared = 0
    n_mnv = 0
    n_skipped = 0
    for rec in pysam.VariantFile(vcf):
        os_scores = list(get_delta_scores(rec, os_ann, dist, mask, flanking_size=10000, precision=2))

        if len(rec.ref) > dist + 1:
            # v0.0.8 reshape-gap guard: cleanly skip records that overrun Illumina 1.3.1's window
            assert os_scores == [], (
                f"expected empty scores for ref_len={len(rec.ref)} > dist+1={dist + 1} "
                f"at {rec.chrom}:{rec.pos}, got {os_scores}"
            )
            n_skipped += 1
            continue

        orig = _orig_get_delta(rec, orig_ann, dist, mask)
        is_mnv = len(rec.ref) > 1 and any(len(a) > 1 for a in rec.alts)
        if is_mnv and orig:
            # Illumina spliceai 1.3.1 emits placeholder dots for in-bounds MNVs/delins;
            # OpenSpliceAI v0.0.8 scores them numerically. (Out-of-bounds/near-end MNVs
            # return [] in both and fall through to the exact equality assertion below.)
            assert all(entry.endswith("|.|.|.|.|.|.|.|.") for entry in orig), (
                f"expected Illumina placeholder dots for MNV at {rec.chrom}:{rec.pos}, got {orig}"
            )
            _assert_valid_numeric_scores(os_scores, dist)
            assert len(os_scores) == len(orig)
            n_mnv += len(os_scores)
            continue

        assert os_scores == orig, (
            f"mismatch at {rec.chrom}:{rec.pos} {rec.ref}->{rec.alts}\n"
            f"  original     : {orig}\n  openspliceai : {os_scores}"
        )
        n_compared += len(os_scores)

    assert n_compared >= 5  # SNV + del + ins + 2 multi-allelic
    assert n_mnv >= 2       # in-bounds MNVs/delins (3 at dist=50; 2 at dist=500 before chr end)
    if dist == 50:
        assert n_skipped == 2
    else:
        assert n_skipped == 0
