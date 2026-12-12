"""CLI version reporting."""

import pytest

from decisiongraph import __version__
from decisiongraph.cli import main


def test_cli_reports_package_version(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--version"])
    assert error.value.code == 0
    assert capsys.readouterr().out.strip().endswith(__version__)
