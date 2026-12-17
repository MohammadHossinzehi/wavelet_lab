def test_cli_smoke(capsys):
    from wavelet_lab.__main__ import main
    for argv in (["filters", "db3"], ["denoise", "--n", "512"], ["bench", "--n", "512", "--trials", "1"],
                 ["basis", "--n", "256", "--depth", "3"], ["lossless", "--n", "256"]):
        assert main(argv) == 0
    out = capsys.readouterr().out
    assert "bit exact reconstruction         : True" in out
