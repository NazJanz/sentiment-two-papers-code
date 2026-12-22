"""Neural network for Model C (Paper C: hybrid CNN-RNN)."""
import torch
import torch.nn as nn


class CNNRNN(nn.Module):
    """Embedding -> Conv1D(64, kernel 1) -> MaxPool(2) -> RNN(64) -> Dropout(0.5) -> 1 output.
    The embedding layer is filled with Word2Vec weights (frozen)."""

    def __init__(self, embedding_matrix, conv_filters=64, rnn_units=64, dropout=0.5):
        super().__init__()
        weights = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        # freeze=True: we copy Word2Vec weights and do not change them (as in the paper)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True, padding_idx=0)
        self.conv = nn.Conv1d(weights.shape[1], conv_filters, kernel_size=1)
        self.pool = nn.MaxPool1d(2)
        self.rnn = nn.RNN(conv_filters, rnn_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(rnn_units, 1)

    def forward(self, x):                       # x: (batch, seq_len) word ids
        e = self.embedding(x)                   # (batch, seq_len, 400)
        c = torch.relu(self.conv(e.transpose(1, 2)))   # (batch, 64, seq_len)
        p = self.pool(c).transpose(1, 2)        # (batch, seq_len/2, 64)
        _, h = self.rnn(p)                      # h: last hidden state (1, batch, 64)
        h = self.dropout(h.squeeze(0))
        return self.out(h).squeeze(1)           # raw score (logit); sigmoid gives probability
