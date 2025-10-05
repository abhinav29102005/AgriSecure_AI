import tensorflow as tf
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers # ⬅️ CHANGE: Import layers explicitly from tensorflow.keras
from tensorflow.keras import models # Needed for sequential/functional API use
import numpy as np

IMG_SIZE = 224
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2
PROJECTION_DIM = 64
NUM_HEADS = 4
TRANSFORMER_LAYERS = 4
NUM_CLASSES = 30

class Patches(layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches
    
    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config

class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )
    def call(self, patch):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        encoded = self.projection(patch) + self.position_embedding(positions)
        return encoded

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches, "projection_dim": self.projection_dim})
        return config

def create_transformer_block(encoded_patches, projection_dim, num_heads):
    x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=projection_dim, dropout=0.1
    )(x1, x1)
    x2 = layers.Add()([attention_output, encoded_patches])   
    x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
    x3 = keras.Sequential([
        layers.Dense(projection_dim * 4, activation="gelu"),
        layers.Dropout(0.1),
        layers.Dense(projection_dim)
    ])(x3)   
    outputs = layers.Add()([x3, x2])
    return outputs

def build_vit_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=input_shape)
    normalized_inputs = layers.Rescaling(1.0 / 255)(inputs) 
    patches = Patches(PATCH_SIZE)(normalized_inputs)
    encoded_patches = PatchEncoder(NUM_PATCHES, PROJECTION_DIM)(patches)
    processed_patches = encoded_patches
    for _ in range(TRANSFORMER_LAYERS):
        processed_patches = create_transformer_block(processed_patches, PROJECTION_DIM, NUM_HEADS)
    representation = layers.LayerNormalization(epsilon=1e-6)(processed_patches)
    representation = layers.GlobalAveragePooling1D()(representation)
    representation = layers.Dropout(0.5)(representation) 
    outputs = layers.Dense(num_classes, activation='softmax')(representation)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
if __name__ == '__main__':
    vit_model = build_vit_model()
    print("ViT Model Architecture Defined.")