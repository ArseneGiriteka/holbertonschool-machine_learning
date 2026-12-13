#!/usr/bin/env python3
"""Module that creates a variational autoencoder"""
import tensorflow.keras as keras


def sampling(args):
    """Samples the latent space with the reparameterization trick

    Args:
        args: list containing the mean and the log variance tensors

    Returns:
        the sampled latent representation
    """
    mean, log_var = args
    epsilon = keras.backend.random_normal(shape=keras.backend.shape(mean))
    return mean + keras.backend.exp(log_var / 2) * epsilon


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Creates a variational autoencoder

    Args:
        input_dims: integer containing the dimensions of the model input
        hidden_layers: list containing the number of nodes for each hidden
            layer in the encoder, reversed for the decoder
        latent_dims: integer containing the dimensions of the latent space

    Returns:
        encoder, decoder, auto: the encoder model (which outputs the latent
            representation, the mean and the log variance), the decoder
            model and the full autoencoder model
    """
    enc_input = keras.Input(shape=(input_dims,))
    x = enc_input
    for nodes in hidden_layers:
        x = keras.layers.Dense(nodes, activation='relu')(x)
    mean = keras.layers.Dense(latent_dims, activation=None)(x)
    log_var = keras.layers.Dense(latent_dims, activation=None)(x)
    latent = keras.layers.Lambda(sampling)([mean, log_var])
    encoder = keras.Model(enc_input, [latent, mean, log_var])

    dec_input = keras.Input(shape=(latent_dims,))
    x = dec_input
    for nodes in reversed(hidden_layers):
        x = keras.layers.Dense(nodes, activation='relu')(x)
    output = keras.layers.Dense(input_dims, activation='sigmoid')(x)
    decoder = keras.Model(dec_input, output)

    auto_input = keras.Input(shape=(input_dims,))
    z, mu, log_sig = encoder(auto_input)
    auto = keras.Model(auto_input, decoder(z))

    # KL divergence between the latent distribution and a standard normal
    kl = 1 + log_sig - keras.backend.square(mu) - keras.backend.exp(log_sig)
    kl = -0.5 * keras.backend.sum(kl, axis=-1)
    auto.add_loss(keras.backend.mean(kl))

    # Keras averages the cross-entropy over the features: the weight turns
    # it back into a sum, so that it is on the same scale as the KL term
    auto.compile(optimizer='adam', loss='binary_crossentropy',
                 loss_weights=input_dims)

    return encoder, decoder, auto
