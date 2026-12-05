"""Hardening + window-centering checks from the predict/variant validation audit."""
import pytest
import torch

from openspliceai.constants import SL


def test_load_pytorch_models_rejects_unsupported_flanking(packaged_80nt_state):
    """Hardening: predict.load_pytorch_models must raise (not silently build an 80nt model)
    when given a flanking size outside {80,400,2000,10000}, mirroring variant/utils.py."""
    from openspliceai.predict import predict as predict_mod
    with pytest.raises(ValueError):
        predict_mod.load_pytorch_models(packaged_80nt_state, torch.device("cpu"), SL, 999)


@pytest.mark.parametrize("flank,dist", [(80, 50), (400, 50), (80, 1000)])
def test_ref_window_is_centered_on_ref_allele(variant_inputs, flank, dist):
    """Concern #4: variant's window seq[pos-wid//2-1 : pos+wid//2] places the REF allele exactly
    at index wid//2 — the check get_delta_scores relies on before scoring."""
    from pyfaidx import Fasta
    ref_path, _ann, vcf_path = variant_inputs
    fa = Fasta(ref_path, sequence_always_upper=True, rebuild=False)
    chrom = list(fa.keys())[0]
    cov = 2 * dist + 1
    wid = flank + cov
    with open(vcf_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            c = line.split("\t")
            pos, ref = int(c[1]), c[3]
            seq = str(fa[chrom][pos - wid // 2 - 1: pos + wid // 2])
            assert len(seq) == wid
            assert seq[wid // 2: wid // 2 + len(ref)].upper() == ref.upper()


@pytest.mark.parametrize("which", ["predict", "variant"])
def test_model_dir_with_stray_non_state_dict_file_exits_cleanly(tmp_path, packaged_80nt_state, which, capsys, caplog):
    """A non-state-dict .pt in a model directory (e.g. calibrate's temperature.pt) must abort with
    SystemExit(1) naming the offending file -- never a raw TypeError traceback, and never a
    silently smaller ensemble."""
    import shutil

    d = tmp_path / "models"
    d.mkdir()
    shutil.copy(packaged_80nt_state, d / "model_80nt_rs10.pt")
    torch.save(torch.ones(3), d / "temperature.pt")

    with pytest.raises(SystemExit) as excinfo:
        if which == "predict":
            from openspliceai.predict import predict as predict_mod
            predict_mod.load_pytorch_models(str(d), torch.device("cpu"), SL, 80)
        else:
            from openspliceai.variant import utils as vu
            vu.load_pytorch_models(str(d), 80)
    assert excinfo.value.code == 1
    reported = capsys.readouterr().out + caplog.text
    assert "temperature.pt" in reported


@pytest.mark.parametrize("which", ["predict", "variant"])
def test_model_dir_with_flanking_mismatched_member_aborts(tmp_path, repo_root, packaged_80nt_state, which, capsys, caplog):
    """An ensemble directory mixing 80nt and 400nt checkpoints aborts (fail-closed) and names the
    incompatible file instead of skipping it."""
    import shutil

    other = repo_root / "models" / "openspliceai-honeybee" / "400nt" / "model_400nt_rs10.pt"
    if not other.exists():
        pytest.skip(f"packaged 400nt checkpoint not found: {other}")
    d = tmp_path / "models"
    d.mkdir()
    shutil.copy(packaged_80nt_state, d / "a_model_80nt.pt")
    shutil.copy(other, d / "b_model_400nt.pt")

    with pytest.raises(SystemExit) as excinfo:
        if which == "predict":
            from openspliceai.predict import predict as predict_mod
            predict_mod.load_pytorch_models(str(d), torch.device("cpu"), SL, 80)
        else:
            from openspliceai.variant import utils as vu
            vu.load_pytorch_models(str(d), 80)
    assert excinfo.value.code == 1
    reported = capsys.readouterr().out + caplog.text
    assert "b_model_400nt.pt" in reported
