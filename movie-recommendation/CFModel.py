import numpy as np
from tensorflow.keras.layers import Embedding, Reshape, Dot
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input


class CFModel(Model):
    def __init__(self, n_users, n_items, k_factors=50, **kwargs):
        super(CFModel, self).__init__(**kwargs)

        # Inputs
        user_input = Input(shape=(1,))
        item_input = Input(shape=(1,))

        # User embedding
        user_embedding = Embedding(
            input_dim=n_users + 1,
            output_dim=k_factors,
            input_length=1
        )(user_input)
        user_vec = Reshape((k_factors,))(user_embedding)

        # Item embedding
        item_embedding = Embedding(
            input_dim=n_items + 1,
            output_dim=k_factors,
            input_length=1
        )(item_input)
        item_vec = Reshape((k_factors,))(item_embedding)

        # Dot product (matrix factorization)
        rating = Dot(axes=1)([user_vec, item_vec])

        # Build model
        self.model = Model(inputs=[user_input, item_input], outputs=rating)

    def call(self, inputs):
        return self.model(inputs)

    def rate(self, user_id, item_id):
        return self.predict(
            [np.array([user_id]), np.array([item_id])]
        )[0][0]
