#!/usr/bin/env python3
"""Module that creates a vanilla autoencoder"""
import tensorflow.keras as keras


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Creates a vanilla (fully connected) autoencoder

    Args:
        input_dims: integer containing the dimensions of the model input
        hidden_layers: list containing the number of nodes for each hidden
            layer in the encoder, reversed for the decoder
        latent_dims: integer containing the dimensions of the latent space

    Returns:
        encoder, decoder, auto: the encoder model, the decoder model and
            the full autoencoder model
    """
    enc_input = keras.Input(shape=(input_dims,))
    x = enc_input
    for nodes in hidden_layers:
        x = keras.layers.Dense(nodes, activation='relu')(x)
    latent = keras.layers.Dense(latent_dims, activation='relu')(x)
    encoder = keras.Model(enc_input, latent)

    dec_input = keras.Input(shape=(latent_dims,))
    x = dec_input
    for nodes in reversed(hidden_layers):
        x = keras.layers.Dense(nodes, activation='relu')(x)
    output = keras.layers.Dense(input_dims, activation='sigmoid')(x)
    decoder = keras.Model(dec_input, output)

    auto_input = keras.Input(shape=(input_dims,))
    auto = keras.Model(auto_input, decoder(encoder(auto_input)))
    auto.compile(optimizer='adam', loss='binary_crossentropy')

    return encoder, decoder, auto
