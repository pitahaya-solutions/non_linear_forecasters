import runpy

import optuna
import pytest


@pytest.mark.parametrize(
    'options,expected_storage,expected_name,expected_trials',
    [
        ([], 'sqlite:///mydb_lstm_crypto_raw_GP_1h_w_lag.db',
         'lstm_cryptoraw_study_PeriodicMaternKernel', 40),
        (['--trials', '2', '--storage', 'sqlite:///custom.db', '--study_name', 'custom'],
         'sqlite:///custom.db', 'custom', 2),
    ],
)
def test_hourly_cli_runs_selected_study(
    monkeypatch, options, expected_storage, expected_name, expected_trials
):
    class Study:
        def enqueue_trial(self, params):
            assert isinstance(params, dict)

        def optimize(self, objective, n_trials):
            assert callable(objective)
            assert n_trials == expected_trials
            calls.append('optimized')

    calls = []

    def load_study(*, study_name, storage):
        assert study_name == expected_name
        assert storage == expected_storage
        return Study()

    monkeypatch.setattr(optuna, 'load_study', load_study)
    monkeypatch.setattr('sys.argv', ['hourly-search', *options])
    runpy.run_module('src.optuna_trial_function_price_hourly', run_name='__main__')
    assert calls == ['optimized']


def test_hourly_cli_rejects_nonpositive_trials(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['hourly-search', '--trials', '0'])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module('src.optuna_trial_function_price_hourly', run_name='__main__')
    assert exc.value.code == 2
    assert '--trials must be positive' in capsys.readouterr().err
