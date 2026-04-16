import numpy as np


class NoCompression:
    def compress_batch(self, x: np.ndarray) -> np.ndarray:
        return x


class MPSCompression:
    def __init__(self, tensor_shape, out_dim):
        self.tensor_shape = tensor_shape
        self.out_dim = out_dim

    def compress_vector(self, x: np.ndarray) -> np.ndarray:
        if np.prod(self.tensor_shape) != x.shape[0]:
            raise ValueError(
                f"tensor_shape {self.tensor_shape} does not match feature dim {x.shape[0]}"
            )

        # Temporary placeholder:
        # reshape, flatten, truncate
        t = x.reshape(self.tensor_shape)
        z = t.reshape(-1)[: self.out_dim]

        # normalize to [-1, 1] for qttention / angle-friendly input
        max_abs = np.max(np.abs(z))
        if max_abs > 1e-8:
            z = z / max_abs
        z = np.clip(z, -1.0, 1.0)

        return z.astype(np.float32)

    def compress_batch(self, x: np.ndarray) -> np.ndarray:
        batch, seq_len, feat = x.shape
        out = np.empty((batch, seq_len, self.out_dim), dtype=np.float32)

        for b in range(batch):
            for t in range(seq_len):
                out[b, t] = self.compress_vector(x[b, t])

        return out