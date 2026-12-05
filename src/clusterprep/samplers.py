import torch
from torch.utils.data import Sampler


class BalancedRRSampler(Sampler):
    """
    Each epoch:
    - Every simulated RR is sampled exactly once.
    - The same number of real nRR samples is drawn.
    - Geometric variants are selected randomly.
    """

    def __init__(self, labels, n_variants=24, seed=42):
        labels = torch.as_tensor(labels)

        self.positive = torch.where(labels == 1)[0]
        self.negative = torch.where(labels == 0)[0]

        if not len(self.positive) or not len(self.negative):
            raise ValueError("Both classes are required")

        self.n_variants = n_variants
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return 2 * len(self.positive)

    def __iter__(self):
        n = len(self.positive)

        # Every RR is used once.
        positive = self.positive

        # Oversampling of real nRR.
        negative = self.negative[
            torch.randint(
                len(self.negative),
                (n,),
                generator=self.generator,
            )
        ]

        indices = torch.cat([positive, negative])

        # Random geometric augmentation.
        variants = torch.randint(
            self.n_variants,
            (len(indices),),
            generator=self.generator,
        )

        indices = indices * self.n_variants + variants

        # Shuffle both classes together.
        permutation = torch.randperm(
            len(indices),
            generator=self.generator,
        )

        return iter(indices[permutation].tolist())
