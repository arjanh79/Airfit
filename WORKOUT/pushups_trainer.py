

import os

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset


from WORKOUT.pushups_dataset import PushUpsDataset


class PushUpsModel(nn.Module):
    def __init__(self, workout_length: int = 11, embedding_dim: int = 4):
        super().__init__()
        self.workout_length = workout_length

        self.seq_emb = nn.Embedding(self.workout_length + 1, embedding_dim, padding_idx=0)
        self.eid_emb = nn.Embedding(5 + 1, embedding_dim, padding_idx=0)

        self.rep_block = nn.Sequential(nn.Linear(1, embedding_dim),
                                  nn.LayerNorm(embedding_dim),
                                  nn.LeakyReLU(0.03),
                                  nn.Linear(embedding_dim, embedding_dim)
                                )
        d_model = embedding_dim * 3

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, batch_first=True, dim_feedforward=16)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.classifier = nn.Linear(d_model, 1)

        self.base_x_seq = torch.arange(1, self.workout_length + 1, dtype=torch.int64)
        self.base_x_eid = torch.tensor([1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1], dtype=torch.int64)


    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size, seq_len = x.shape

        x_seq = self.seq_emb(self.base_x_seq.expand(batch_size, -1))
        x_rep = self.rep_block(x.unsqueeze(-1))
        x_eid = self.eid_emb(self.base_x_eid.expand(batch_size, -1))

        x = torch.cat((x_seq, x_rep, x_eid), dim=-1)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len
        )

        x = self.transformer(x, mask=causal_mask)

        logits = self.classifier(x).squeeze(-1)

        return logits




class PushUpsTrainer:
    def __init__(self):
        self.model = PushUpsModel()
        if os.path.exists('best_model.pth'):
            state_dict = torch.load('best_model.pth', weights_only=True)
            self.model.load_state_dict(state_dict)

        self.ds = PushUpsDataset()

        test_size = 14 # Keep an eye on the weighted loss.
        test_samples = min(len(self.ds), test_size + 1) # 1 synthic + 14 real samples

        self.train_dl = DataLoader(self.ds, shuffle=False, batch_size=32)
        self.test_dl = DataLoader(Subset(self.ds, range(1, test_samples)), shuffle=False, batch_size=test_size) # only keep the real samples.

        self.optimizer = optim.AdamW(self.model.parameters(), weight_decay=0.001, lr=0.0001)
        self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')


    def train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_items = 0

        for x, y, weighted_loss in self.train_dl:
            self.optimizer.zero_grad()
            loss = self.loss_fn(self.model(x), y)
            loss = loss * weighted_loss

            loss = torch.mean(loss)

            loss.backward()
            self.optimizer.step()

            batch_len = x.size(0)
            total_loss += loss.item() * batch_len
            total_items += batch_len

        print(f'   Train Loss: {(total_loss / total_items):.05f}')
        return self.eval()


    def eval(self) -> float:
        self.model.eval()
        with torch.no_grad():
            x, y, weighted_loss = next(iter(self.test_dl))
            loss = self.loss_fn(self.model(x), y)
            loss = loss * weighted_loss

        return loss.mean()



    def train_model(self, num_epochs = 10000) -> None:
        best_loss = float('inf')
        no_improvement = 0

        for epoch in range(num_epochs):
            loss = self.train_one_epoch()
            print(f'{epoch:03d} Eval Loss: {loss.item():.5f}\n')
            if (best_loss - loss) > 0.00005:
                best_loss = loss
                no_improvement = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
                print('^^ BEST MODEL')
            else:
                no_improvement += 1
                if no_improvement == 50:
                    break



if __name__ == '__main__':
    pushups_trainer = PushUpsTrainer()
    pushups_trainer.train_model()


