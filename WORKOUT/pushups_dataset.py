from typing import Tuple

import torch
from torch.utils.data import Dataset

import numpy as np


class PushUpsDataset(Dataset):
    def __init__(
            self,
            datafile: str = 'progress.txt',
            workout_length: int = 11,
            add_upper_limit: bool = True
        ):
        super().__init__()
        self.workout_length = workout_length
        self.datafile = datafile

        x, y = self._read_data()
        weighted_loss = self._create_weighted_loss(len(y))

        if add_upper_limit and len(x) > 0:
            x, y, weighted_loss = self._append_upper_limits(x, y, weighted_loss)

        self.x = x
        self.y = y
        self.weighted_loss = weighted_loss

    def _read_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # Ensure I have a 2D array, avoiding issues with 1 workout.
        data = np.atleast_2d(np.genfromtxt(self.datafile, delimiter=','))
        if data.shape[1] != self.workout_length * 2:
            raise ValueError(
                f'Error in progress.txt. File does not have correct number of columns. Found {data.shape[1]}, expected {self.workout_length * 2}'
            )

        data = data[::-1].copy()  # copy to avoid issues with flipping
        x = torch.tensor(data[:,:self.workout_length], dtype=torch.float32)
        y = torch.tensor(data[:,self.workout_length:], dtype=torch.float32)

        return x, y


    @staticmethod
    def _append_upper_limits(x: torch.Tensor, y: torch.Tensor, weighted_loss: torch.Tensor) \
            -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        max_success = torch.ceil(torch.max(x * y, dim=0).values * 1.25).to(x.dtype).unsqueeze(0)
        fail_tensor = torch.zeros((1, y.shape[1]), dtype=torch.float32)

        limit_loss = torch.ones((1, weighted_loss.shape[1]), dtype=torch.float32)

        x = torch.cat((max_success, x), dim=0)
        y = torch.cat((fail_tensor, y), dim=0)
        weighted_loss = torch.cat((limit_loss, weighted_loss), dim=0)
        return x, y, weighted_loss


    @staticmethod
    def _create_weighted_loss(num_workouts: int) -> torch.Tensor:
        weighted_loss = torch.linspace(0, torch.pi, 14)
        weighted_loss = (torch.cos(weighted_loss) + 1.1) / 2.1
        weighted_loss = torch.clamp(weighted_loss, 0.05, 1)

        if len(weighted_loss) < num_workouts:
            to_add = num_workouts - len(weighted_loss)
            added_loss = torch.zeros(to_add) + 0.05
            weighted_loss = torch.cat((weighted_loss, added_loss))

        return weighted_loss[:num_workouts].unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index], self.weighted_loss[index]



if __name__ == '__main__':
    dataset = PushUpsDataset()
    print(len(dataset), dataset.x.shape, dataset.y.shape, dataset.weighted_loss.shape)