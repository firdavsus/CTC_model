import math
import torch
import torch.nn as nn
from datasets import load_dataset
import torchaudio
import torchaudio.transforms as T
from torch.nn.utils.rnn import pad_sequence

# ==========================================
# 1. TOKENIZER FOR UZBEK LATIN
# ==========================================
class UzbekTokenizer:
    def __init__(self):
        self.blank_token = "_"
        
        self.chars = [
            self.blank_token, ' ', 'a', 'b', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 
            'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'x', 'y', 'z',
            'o‘', 'g‘', 'sh', 'ch', 'ng', '’', "'", "`"
        ]
        self.char_to_id = {char: idx for idx, char in enumerate(self.chars)}
        self.id_to_char = {idx: char for idx, char in enumerate(self.chars)}

    def encode(self, text):
        text = text.lower().strip()
        tokens = []
        i = 0
        while i < len(text):
            if i + 2 <= len(text) and text[i:i+2] in self.char_to_id:
                tokens.append(self.char_to_id[text[i:i+2]])
                i += 2
            elif text[i] in self.char_to_id:
                tokens.append(self.char_to_id[text[i]])
                i += 1
            else:
                i += 1 
        return torch.LongTensor(tokens)

    def decode(self, token_ids):
        """Greedy CTC Decoder decoding logic."""
        decoded_chars = []
        prev_token = None
        
        for token in token_ids:
            token = token.item() if isinstance(token, torch.Tensor) else token
            # Rule 1: Skip CTC blank tokens
            if token == 0: 
                prev_token = token
                continue
            # Rule 2: Skip consecutive repeating characters
            if token == prev_token:
                continue
                
            decoded_chars.append(self.id_to_char.get(token, ""))
            prev_token = token
            
        return "".join(decoded_chars)

    @property
    def vocab_size(self):
        return len(self.chars)


# ==========================================
# 2. MODEL DEFINITION
# ==========================================
class MODEL(nn.Module):
    def __init__(self, dim=256, layers=4, inp_dim=128, vocab=34, context_window=5):
        super().__init__()
        self.context = context_window

        effective_inp_dim = (2 * context_window + 1) * inp_dim

        modules = []
        modules.append(nn.Linear(effective_inp_dim, dim))
        modules.append(nn.LayerNorm(dim))

        for _ in range(layers):
            modules.append(nn.Linear(dim, dim))
            modules.append(nn.LayerNorm(dim))
            modules.append(nn.ReLU()) 

        modules.append(nn.Linear(dim, vocab))
        self.module = nn.ModuleList(modules)
        
    def forward(self, x):
        # x shape: [Batch, Time, Mels]
        batch, time, mels = x.shape

        x_padded = torch.nn.functional.pad(x.permute(0, 2, 1), (self.context, self.context), mode='constant', value=0)
        x_padded = x_padded.permute(0, 2, 1) # Back to [Batch, Time + padding, Mels]

        windows = x_padded.unfold(1, 2 * self.context + 1, 1)
        x = windows.contiguous().view(batch, time, -1)
        
        for layer in self.module:
            x = layer(x)
        
        return torch.log_softmax(x, dim=-1)


# ==========================================
# 3. DATALOADER MANAGEMENT
# ==========================================
class Dataloader:
    def __init__(self, batch=16):
        super().__init__()
        self.train = load_dataset("google/fleurs", "uz_uz", split="train")
        self.test = load_dataset("google/fleurs", "uz_uz", split="test")

        self.train_length = len(self.train)
        self.test_length = len(self.test)

        self.spectrogram = T.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,       
            hop_length=160,  
            n_mels=128    
        )
        self.idx = 0
        self.batch = batch

    def get_mel(self, audio_dic):
        audio_tr = torch.from_numpy(audio_dic["array"]).float().unsqueeze(0)
        spec = self.spectrogram(audio_tr)
        return spec

    def next_batch(self, split="train"):
        dataset = self.train if split == "train" else self.test
        max_len = len(dataset)
        
        if self.idx + self.batch > max_len:
            self.idx = 0 

        batch = []
        batch_text = []
        input_lengths = []

        for i in range(self.batch):
            item = dataset[self.idx + i]
            audio = item["audio"]
            spec = self.get_mel(audio)
            
            input_lengths.append(spec.shape[2]) 
            
            batch.append(spec)
            batch_text.append(item["transcription"])

        self.idx += self.batch

        processed_tensors = [t.squeeze(0).permute(1, 0) for t in batch]
        batched_tensor = pad_sequence(processed_tensors, batch_first=True, padding_value=0.0)

        return batched_tensor, batch_text, torch.LongTensor(input_lengths)


# ==========================================
# 4. TRAINER PIPELINE WITH EVALUATION
# ==========================================
class Trainer:
    def __init__(self):
        self.tokenizer = UzbekTokenizer()
        self.dataloader = Dataloader(batch=16)
        
        self.model = MODEL(vocab=self.tokenizer.vocab_size)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-4)
        self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    def train_step(self):
        self.model.train()
        self.optimizer.zero_grad()

        batch_specs, batch_texts, input_lengths = self.dataloader.next_batch(split="train")
        
        tokenized_targets = [self.tokenizer.encode(t) for t in batch_texts]
        target_lengths = torch.LongTensor([len(t) for t in tokenized_targets])
        targets = torch.cat(tokenized_targets)

        log_probs = self.model(batch_specs)
        log_probs = log_probs.permute(1, 0, 2)

        loss = self.criterion(log_probs, targets, input_lengths, target_lengths)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate_test_subset(self, num_examples=5):
        """Computes loss metrics, effective tokens, and generates predictions alongside references."""
        self.model.eval()
        
        # Temporarily force batch size to match evaluation constraints
        old_batch = self.dataloader.batch
        self.dataloader.batch = num_examples
        self.dataloader.idx = 0 # Reset test lookup back to start index
        
        batch_specs, batch_texts, input_lengths = self.dataloader.next_batch(split="test")
        
        # Revert batch sizing back to normal training profiles safely
        self.dataloader.batch = old_batch

        tokenized_targets = [self.tokenizer.encode(t) for t in batch_texts]
        target_lengths = torch.LongTensor([len(t) for t in tokenized_targets])
        targets = torch.cat(tokenized_targets)

        with torch.no_grad():
            log_probs = self.model(batch_specs) # [Batch, Time, Vocab]
            
            # Prepare inputs explicitly for CTCLoss check
            ctc_inputs = log_probs.permute(1, 0, 2)
            loss = self.criterion(ctc_inputs, targets, input_lengths, target_lengths).item()

            argmax_predictions = torch.argmax(log_probs, dim=-1)

        print("\n" + "="*50)
        print("                TEST SUBSET METRICS")
        print("="*50)
        print(f"Overall Subset CTC Loss: {loss:.4f}")

        avg_time_sequence = input_lengths.float().mean().item()

        n_effective = math.exp(loss / avg_time_sequence)
        print(f"N Effective Tokens Per Frame: {n_effective:.4f}")
        print("="*50 + "\n")

        for b_idx in range(num_examples):

            valid_frames = argmax_predictions[b_idx, :input_lengths[b_idx]]

            predicted_text = self.tokenizer.decode(valid_frames)
            true_text = batch_texts[b_idx]

            print(f"--- Example {b_idx + 1} ---")
            print(f"TRUE: {true_text}")
            print(f"PRED: {predicted_text}")
            print("-" * 30)


if __name__ == "__main__":
    trainer = Trainer()
    print("Starting training phase loops...")
    for step in range(1_000): 
        loss_val = trainer.train_step()
        print(f"Step {step+1} | CTC Loss: {loss_val:.4f}")
        
    trainer.evaluate_test_subset(num_examples=5)