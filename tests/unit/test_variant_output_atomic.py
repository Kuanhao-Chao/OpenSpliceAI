"""Unit coverage for safe atomic VCF publication, non-annotation contig pass-through,
compressed VCF validation, special-file handling, and scoped deterministic inference."""

import os
import signal
import types

import pysam
import pytest
import torch


class _FakeAnnotator:
    """Small scorer stand-in; only fields used by ``variant.variant`` are needed."""

    chroms = ("chr1",)
    ref_fasta = {
        "chr1": "A" * 20,
        "chrAlt": "C" * 20,
    }


def _write_vcf(path):
    # Deliberately omit chrAlt from the header. This is the production failure mode:
    # htslib accepts the input text but cannot write its alt-contig record unless the
    # destination header is repaired first.
    path.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=20>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t2\trs1\tA\tC\t.\tPASS\t.\n"
        "chrAlt\t2\trsAlt\tC\tT\t.\tPASS\t.\n"
    )


def _args(input_vcf, output_vcf, batch_size=1):
    return types.SimpleNamespace(
        input_vcf=str(input_vcf),
        output_vcf=str(output_vcf),
        ref_genome="unused.fa",
        annotation="unused.tsv",
        model="unused.pt",
        flanking_size=80,
        distance=50,
        mask=1,
        model_type="pytorch",
        precision=5,
        batch_size=batch_size,
    )


def _temporary_files(output_path):
    return list(output_path.parent.glob(f".{output_path.name}.*.tmp"))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_missing_reference_contig_is_declared_and_passed_through(
    tmp_path, monkeypatch, batch_size
):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf"
    _write_vcf(source)

    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    scored_chroms = []

    def score_one(record, *_args):
        scored_chroms.append(record.chrom)
        return ["C|GENE1|0.10000|0|0|0|1|0|0|0"]

    def score_batch(records, *_args):
        scored_chroms.extend(record.chrom for record in records)
        return [["C|GENE1|0.10000|0|0|0|1|0|0|0"] for _ in records]

    monkeypatch.setattr(variant_mod, "get_delta_scores", score_one)
    monkeypatch.setattr(variant_mod, "get_delta_scores_batched", score_batch)

    variant_mod.variant(_args(source, output, batch_size=batch_size))

    assert scored_chroms == ["chr1"]
    assert _temporary_files(output) == []
    with pysam.VariantFile(output) as result:
        assert result.header.contigs["chrAlt"].length == 20
        records = list(result)
    assert len(records) == 2
    assert records[0].info["OpenSpliceAI"] == (
        "C|GENE1|0.10000|0|0|0|1|0|0|0",
    )
    assert records[1].chrom == "chrAlt"
    assert records[1].pos == 2
    assert records[1].id == "rsAlt"
    assert records[1].ref == "C"
    assert records[1].alts == ("T",)
    assert "OpenSpliceAI" not in records[1].info


def test_success_uses_same_directory_atomic_replace(tmp_path, monkeypatch):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "nested" / "result.vcf"
    _write_vcf(source)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    monkeypatch.setattr(variant_mod, "get_delta_scores", lambda *_args: [])

    real_replace = os.replace
    replace_calls = []

    def recording_replace(source_path, destination_path):
        replace_calls.append((source_path, destination_path))
        real_replace(source_path, destination_path)

    monkeypatch.setattr(variant_mod.os, "replace", recording_replace)

    previous_umask = os.umask(0o022)
    try:
        variant_mod.variant(_args(source, output))
    finally:
        os.umask(previous_umask)

    assert len(replace_calls) == 1
    temporary, destination = replace_calls[0]
    assert os.path.dirname(temporary) == str(output.parent)
    assert destination == str(output)
    assert output.exists()
    assert output.stat().st_mode & 0o777 == 0o644
    assert _temporary_files(output) == []


def test_compressed_vcf_gz_atomic_roundtrip(tmp_path, monkeypatch):
    """Writing to .vcf.gz produces genuine BGZF-compressed output and passes validation."""
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf.gz"
    _write_vcf(source)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    monkeypatch.setattr(
        variant_mod, "get_delta_scores", lambda *_args: ["C|GENE1|0.25|0.00|0.00|0.00|-2|0|0|0"]
    )

    variant_mod.variant(_args(source, output))

    assert output.exists()
    assert _temporary_files(output) == []
    assert output.read_bytes()[:2] == b"\x1f\x8b"
    with pysam.VariantFile(output) as result:
        records = list(result)
    assert len(records) == 2
    assert records[0].info["OpenSpliceAI"] == ("C|GENE1|0.25|0.00|0.00|0.00|-2|0|0|0",)


def test_dev_null_streams_without_atomic_temp_file(tmp_path, monkeypatch):
    """Non-regular destinations like /dev/null stream directly without os.replace."""
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    _write_vcf(source)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    monkeypatch.setattr(variant_mod, "get_delta_scores", lambda *_args: [])

    assert variant_mod._output_path(os.devnull) is None
    variant_mod.variant(_args(source, os.devnull))


def test_scoring_failure_preserves_existing_final_and_cleans_temp(tmp_path, monkeypatch):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf"
    _write_vcf(source)
    original = b"existing completed output\n"
    output.write_bytes(original)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())

    def fail_scoring(*_args):
        raise RuntimeError("simulated model failure")

    monkeypatch.setattr(variant_mod, "get_delta_scores", fail_scoring)

    with pytest.raises(RuntimeError, match="simulated model failure"):
        variant_mod.variant(_args(source, output))

    assert output.read_bytes() == original
    assert _temporary_files(output) == []


def test_batched_result_length_mismatch_raises_and_cleans_temp(tmp_path, monkeypatch):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf"
    _write_vcf(source)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    monkeypatch.setattr(variant_mod, "get_delta_scores_batched", lambda *_args: [])

    with pytest.raises(RuntimeError, match="one result per record"):
        variant_mod.variant(_args(source, output, batch_size=2))

    assert not output.exists()
    assert _temporary_files(output) == []


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="SIGTERM is unavailable")
def test_termination_signal_preserves_existing_final_and_cleans_temp(tmp_path, monkeypatch):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf"
    _write_vcf(source)
    original = b"existing completed output\n"
    output.write_bytes(original)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())

    def terminate_during_scoring(*_args):
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(variant_mod, "get_delta_scores", terminate_during_scoring)

    with pytest.raises(InterruptedError, match="interrupted by signal"):
        variant_mod.variant(_args(source, output))

    assert output.read_bytes() == original
    assert _temporary_files(output) == []


def test_validation_failure_preserves_existing_final_and_cleans_temp(tmp_path, monkeypatch):
    from openspliceai.variant import variant as variant_mod

    source = tmp_path / "input.vcf"
    output = tmp_path / "result.vcf"
    _write_vcf(source)
    original = b"existing completed output\n"
    output.write_bytes(original)
    monkeypatch.setattr(variant_mod, "Annotator", lambda *_args: _FakeAnnotator())
    monkeypatch.setattr(variant_mod, "get_delta_scores", lambda *_args: [])

    def fail_validation(*_args):
        raise RuntimeError("simulated validation failure")

    monkeypatch.setattr(variant_mod, "_validate_output", fail_validation)

    with pytest.raises(RuntimeError, match="simulated validation failure"):
        variant_mod.variant(_args(source, output))

    assert output.read_bytes() == original
    assert _temporary_files(output) == []


def test_structural_validation_rejects_wrong_count_and_incomplete_tail(tmp_path):
    from openspliceai.variant.variant import _validate_output

    output = tmp_path / "candidate.vcf"
    output.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=20>\n"
        '##INFO=<ID=OpenSpliceAI,Number=.,Type=String,Description="scores">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t2\t.\tA\tC\t.\tPASS\tOpenSpliceAI=C|G|0|0|0|0|0|0|0|0\n"
    )

    _validate_output(output, expected_records=1)
    with pytest.raises(RuntimeError, match="record count"):
        _validate_output(output, expected_records=2)

    output.write_bytes(output.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="newline-terminated"):
        _validate_output(output, expected_records=1)


@pytest.mark.parametrize(
    "annotation,should_pass",
    [
        ("C|G|0.50|-0.25|0.00|1.00|-5|10|0|3", True),
        ("CA|G|.|.|.|.|.|.|.|.", True),
        ("C|G|nan|0|0|0|0|0|0|0", False),
        ("C|G|1.5|0|0|0|0|0|0|0", False),
        ("C|G|0|0|0|0|1.5|0|0|0", False),
        ("|G|0|0|0|0|0|0|0|0", False),
        ("C|G|0|0|0", False),
    ],
)
def test_structural_validation_checks_score_and_position_fields(tmp_path, annotation, should_pass):
    from openspliceai.variant.variant import _validate_output

    output = tmp_path / "candidate.vcf"
    output.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=20>\n"
        '##INFO=<ID=OpenSpliceAI,Number=.,Type=String,Description="scores">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr1\t2\t.\tA\tC\t.\tPASS\tOpenSpliceAI={annotation}\n"
    )
    if should_pass:
        _validate_output(output, expected_records=1)
    else:
        with pytest.raises(RuntimeError, match="malformed OpenSpliceAI"):
            _validate_output(output, expected_records=1)


def test_batched_inference_settings_scopes_determinism_and_restores(monkeypatch):
    from openspliceai.variant.utils import _batched_inference_settings

    before = (
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )

    monkeypatch.setenv("OSAI_DETERMINISTIC", "1")
    monkeypatch.setenv("OSAI_CUDNN_BENCH", "1")
    monkeypatch.setenv("OSAI_TF32", "1")

    with _batched_inference_settings():
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.are_deterministic_algorithms_enabled() is True

    after = (
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    assert after == before

    # Exception inside the context must still restore every process-global flag.
    with pytest.raises(RuntimeError, match="boom"):
        with _batched_inference_settings():
            assert torch.are_deterministic_algorithms_enabled() is True
            raise RuntimeError("boom")
    assert torch.are_deterministic_algorithms_enabled() == before[4]

    # Invalid flag value must fail fast.
    monkeypatch.setenv("OSAI_DETERMINISTIC", "2")
    with pytest.raises(ValueError, match="OSAI_DETERMINISTIC must be 0 or 1"):
        with _batched_inference_settings():
            pass
