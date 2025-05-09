import numpy as np


class SinusoidalPosEmb:
    def __init__(self, depth, scale):
        self.num_positions = 175
        self.depth = depth
        self.scale = scale
        self.embeddings = self._generate_embeddings()
        print(
            f"SinusoidalPosEmb: Depth: {depth}, Scale: {scale} => {self.embeddings.shape}"
        )

    def _generate_embeddings(self):
        positions = np.arange(self.num_positions)[:, np.newaxis]
        depths = np.arange(self.depth)[np.newaxis, :]

        # Calculate the angle rates
        angle_rates = 1 / np.power(self.scale, (2 * (depths // 2)) / self.depth)

        # Initialize the embedding array
        embeddings = np.zeros((self.num_positions, self.depth))

        # Apply sine to even indices in the depth dimension and cosine to odd indices
        embeddings[:, 0::2] = np.sin(positions * angle_rates[:, 0::2])
        embeddings[:, 1::2] = np.cos(positions * angle_rates[:, 1::2])

        return embeddings

    def __call__(self, x):
        return self.embeddings[x]


def get_tenc_vectors(num_demos, num_steps, tenc_dim, tenc_scale):
    timesteps = np.array([tt for tt in range(num_steps)])
    tenc = SinusoidalPosEmb(depth=tenc_dim, scale=tenc_scale)
    timesteps = tenc(timesteps)
    # Repeat timesteps for each demo.
    timesteps = np.repeat(timesteps[np.newaxis, :, :], num_demos, axis=0)
    print("Timesteps shape:", timesteps.shape)
    return timesteps
