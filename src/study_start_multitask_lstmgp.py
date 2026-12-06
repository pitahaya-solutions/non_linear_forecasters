import os

import optuna
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--symbols', type=str, nargs='+', default=['BTCUSDT'])
parser.add_argument('--target', type=str, default='Close')
parser.add_argument('--storage', type = str, default='sqlite:///mydb_lstm_crypto_raw_GP_1h_multitask.db')

SYMBOLS = parser.parse_args().symbols
TARGET = parser.parse_args().target


study_name = f'lstm_cryptoraw_study_PeriodicMaternKernel_1h_{SYMBOLS}_{TARGET}_mean_close_mae_v1'
storage_name = parser.parse_args().storage


study = optuna.create_study(
    directions=["minimize"],
    study_name=study_name,
    storage=storage_name,
    load_if_exists=True,
)

