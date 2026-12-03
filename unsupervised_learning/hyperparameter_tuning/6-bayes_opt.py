#!/usr/bin/env python3
"""Bayesian optimization of a Keras classifier's hyperparameters with GPyOpt

Model: a 2-hidden-layer MLP classifying the scikit-learn digits dataset
(8x8 handwritten digits, 10 classes).

Tuned hyperparameters (6):
    learning_rate  Adam learning rate, searched as log10 in [-4, -1.5]
    units1         units in the first hidden layer
    units2         units in the second hidden layer
    dropout        dropout rate after each hidden layer
    l2             L2 weight, searched as log10 in [-6, -2]
    batch_size     mini-batch size

Single metric optimized: best validation accuracy of a training run
(GPyOpt minimizes, so the objective returns 1 - accuracy).
Each run uses early stopping on validation accuracy and keeps a checkpoint
of its best epoch, named after the hyperparameter values.
"""
import os

import GPyOpt
import matplotlib
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0
MAX_ITER = 30
INITIAL_POINTS = 5
CKPT_DIR = 'checkpoints'

DOMAIN = [
    {'name': 'log_learning_rate', 'type': 'continuous',
     'domain': (-4, -1.5)},
    {'name': 'units1', 'type': 'discrete',
     'domain': (16, 32, 64, 128, 256)},
    {'name': 'units2', 'type': 'discrete',
     'domain': (16, 32, 64, 128)},
    {'name': 'dropout', 'type': 'continuous', 'domain': (0.0, 0.5)},
    {'name': 'log_l2', 'type': 'continuous', 'domain': (-6, -2)},
    {'name': 'batch_size', 'type': 'discrete',
     'domain': (16, 32, 64, 128)},
]


def load_data():
    """Loads the digits dataset, scaled to [0, 1] and split 60/20/20

    Returns: (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
    """
    X, y = load_digits(return_X_y=True)
    X = X.astype('float32') / 16.0
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)


(X_TRAIN, Y_TRAIN), (X_VALID, Y_VALID), (X_TEST, Y_TEST) = load_data()
HISTORY = []


def decode(x):
    """Turns one GPyOpt row into a dict of real hyperparameter values"""
    return {
        'learning_rate': float(10 ** x[0]),
        'units1': int(x[1]),
        'units2': int(x[2]),
        'dropout': float(x[3]),
        'l2': float(10 ** x[4]),
        'batch_size': int(x[5]),
    }


def checkpoint_name(hp):
    """Builds a checkpoint filename that states every tuned value"""
    return os.path.join(
        CKPT_DIR,
        'lr{:.2e}_u1-{}_u2-{}_drop{:.2f}_l2-{:.1e}_bs{}.keras'.format(
            hp['learning_rate'], hp['units1'], hp['units2'],
            hp['dropout'], hp['l2'], hp['batch_size']))


def build_model(hp):
    """Builds and compiles the MLP for the given hyperparameters"""
    reg = tf.keras.regularizers.l2(hp['l2'])
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_TRAIN.shape[1],)),
        tf.keras.layers.Dense(hp['units1'], activation='relu',
                              kernel_regularizer=reg),
        tf.keras.layers.Dropout(hp['dropout']),
        tf.keras.layers.Dense(hp['units2'], activation='relu',
                              kernel_regularizer=reg),
        tf.keras.layers.Dropout(hp['dropout']),
        tf.keras.layers.Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(hp['learning_rate']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])
    return model


def train_once(hp):
    """Trains one model with early stopping and a best-epoch checkpoint

    Returns: best validation accuracy of the run, epochs trained, filename
    """
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(hp)
    path = checkpoint_name(hp)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10,
            restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            path, monitor='val_accuracy', save_best_only=True),
    ]
    hist = model.fit(X_TRAIN, Y_TRAIN,
                     validation_data=(X_VALID, Y_VALID),
                     epochs=200, batch_size=hp['batch_size'],
                     callbacks=callbacks, verbose=0)
    return max(hist.history['val_accuracy']), len(hist.epoch), path


def objective(X):
    """GPyOpt objective: 1 - best validation accuracy, one row per call"""
    out = []
    for x in X:
        hp = decode(x)
        acc, epochs, path = train_once(hp)
        HISTORY.append((hp, acc, epochs, path))
        print('run {:2d}: val_acc={:.4f} epochs={:3d} {}'.format(
            len(HISTORY), acc, epochs, os.path.basename(path)))
        out.append([1.0 - acc])
    return np.array(out)


def write_report(bo, filename='bayes_opt.txt'):
    """Writes GPyOpt's report plus every run and the final test score"""
    bo.save_report(filename)
    best = decode(bo.x_opt)
    best_run = min(HISTORY, key=lambda r: 1.0 - r[1])
    model = tf.keras.models.load_model(best_run[3])
    _, test_acc = model.evaluate(X_TEST, Y_TEST, verbose=0)
    with open(filename, 'a') as f:
        f.write('\n========== Hyperparameter search summary ==========\n')
        f.write('Metric optimized: best validation accuracy '
                '(objective = 1 - val_acc)\n')
        f.write('Runs: {} ({} initial + up to {} BO iterations)\n'.format(
            len(HISTORY), INITIAL_POINTS, MAX_ITER))
        f.write('\nBest hyperparameters:\n')
        for k, v in best.items():
            f.write('    {:<14}{}\n'.format(k, v))
        f.write('Best validation accuracy: {:.4f}\n'.format(
            1.0 - float(bo.fx_opt)))
        f.write('Test accuracy of best checkpoint: {:.4f}\n'.format(
            test_acc))
        f.write('Best checkpoint: {}\n'.format(best_run[3]))
        f.write('\nAll runs:\n')
        f.write('{:>3} {:>9} {:>5} {:>5} {:>6} {:>8} {:>4} {:>8} {:>7}\n'
                .format('run', 'lr', 'u1', 'u2', 'drop', 'l2', 'bs',
                        'val_acc', 'epochs'))
        for i, (hp, acc, ep, _) in enumerate(HISTORY, 1):
            f.write('{:>3} {:>9.2e} {:>5} {:>5} {:>6.2f} {:>8.1e} {:>4} '
                    '{:>8.4f} {:>7}\n'.format(
                        i, hp['learning_rate'], hp['units1'],
                        hp['units2'], hp['dropout'], hp['l2'],
                        hp['batch_size'], acc, ep))
    return test_acc


def main():
    """Runs the Bayesian optimization, plots convergence, saves report"""
    os.makedirs(CKPT_DIR, exist_ok=True)
    np.random.seed(SEED)
    bo = GPyOpt.methods.BayesianOptimization(
        f=objective, domain=DOMAIN,
        model_type='GP', acquisition_type='EI',
        initial_design_numdata=INITIAL_POINTS,
        exact_feval=False, maximize=False)
    bo.run_optimization(max_iter=MAX_ITER)

    bo.plot_convergence(filename='convergence.png')
    plt.close('all')
    test_acc = write_report(bo)
    print('Best hyperparameters:', decode(bo.x_opt))
    print('Best validation accuracy: {:.4f}'.format(1.0 - float(bo.fx_opt)))
    print('Test accuracy: {:.4f}'.format(test_acc))


if __name__ == '__main__':
    main()
