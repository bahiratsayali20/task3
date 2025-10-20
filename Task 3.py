"""
Image Captioning (PyTorch) - single-file example

Features:
- EncoderCNN uses a pretrained ResNet-152 to extract image features.
- DecoderRNN uses an embedding layer + LSTM to generate captions.
- Dataset class (CaptionDataset) expects a captions file (one JSON-line per image or a simple CSV) and an images folder.
- Training loop and inference (greedy) provided.

Notes:
- This is example code intended to be adapted. Replace dataset paths and preprocessing as needed.
- For production / best performance: use attention, scheduled sampling, beam search, transformer decoders, and train on MSCOCO.

Requirements:
- torch, torchvision, pillow, tqdm

Run (example):
    python image_captioning.py --mode train --data_dir /path/to/images --captions_file /path/to/captions.json
    python image_captioning.py --mode evaluate --image /path/to/single.jpg --model_path models/decoder.pth

"""

import os
import json
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# -----------------------------
# Vocabulary utilities
# -----------------------------

class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v:k for k,v in self.itos.items()}

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenizer_eng(text):
        return text.lower().strip().split()

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            tokens = self.tokenizer_eng(sentence)
            frequencies.update(tokens)

        for word, freq in frequencies.items():
            if freq >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenizer_eng(text)
        return [self.stoi.get(token, self.stoi['<UNK>']) for token in tokenized_text]

# -----------------------------
# Dataset
# -----------------------------

class CaptionDataset(Dataset):
    """
    captions_file expected format (JSON):
    [
       {"image": "img1.jpg", "caption": "a cat sits on a mat"},
       {"image": "img1.jpg", "caption": "a small cat"},
       ...
    ]
    """
    def __init__(self, images_dir, captions_file, vocabulary=None, transform=None):
        self.images_dir = images_dir
        with open(captions_file, 'r') as f:
            self.captions_data = json.load(f)

        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

        # Group by image: keep one caption per entry is fine for simple training
        self.image_paths = [os.path.join(images_dir, item['image']) for item in self.captions_data]
        self.captions = [item['caption'] for item in self.captions_data]

        if vocabulary is None:
            self.vocab = Vocabulary()
            self.vocab.build_vocabulary(self.captions)
        else:
            self.vocab = vocabulary

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        caption = self.captions[idx]

        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        numericalized_caption = [self.vocab.stoi['<SOS>']] + self.vocab.numericalize(caption) + [self.vocab.stoi['<EOS>']]
        caption_tensor = torch.tensor(numericalized_caption)

        return image, caption_tensor

# collate_fn to pad captions

def collate_fn(batch):
    batch.sort(key=lambda x: len(x[1]), reverse=True)
    images, captions = zip(*batch)
    images = torch.stack(images, 0)

    lengths = [len(cap) for cap in captions]
    max_len = max(lengths)
    padded_captions = torch.zeros(len(captions), max_len).long()

    for i, cap in enumerate(captions):
        end = lengths[i]
        padded_captions[i, :end] = cap

    return images, padded_captions, lengths

# -----------------------------
# Model: Encoder & Decoder
# -----------------------------

class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet152(pretrained=True)
        # Remove last fc and avgpool layers
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.embed = nn.Linear(resnet.fc.in_features, 512)  # project to smaller embedding
        self.bn = nn.BatchNorm1d(512, momentum=0.01)

    def forward(self, images):
        with torch.no_grad():
            features = self.resnet(images)  # (batch, 2048, 1, 1)
        features = features.view(features.size(0), -1)  # (batch, 2048)
        features = self.embed(features)  # (batch, 512)
        features = self.bn(features)
        return features

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1, dropout=0.5):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size

    def forward(self, features, captions, lengths):
        # features: (batch, embed_size) -- to be used as first input
        embeddings = self.embed(captions)  # (batch, max_len, embed_size)
        # prepend features as first time-step input
        features = features.unsqueeze(1)  # (batch, 1, embed_size)
        inputs = torch.cat((features, embeddings), 1)

        packed = nn.utils.rnn.pack_padded_sequence(inputs, [l+1 for l in lengths], batch_first=True, enforce_sorted=True)
        hiddens, _ = self.lstm(packed)
        outputs = self.linear(hiddens.data)
        return outputs

    def sample(self, features, max_len=20, vocab=None, device='cpu'):
        """Generate caption (greedy) given image features"""
        sampled_ids = []
        inputs = features.unsqueeze(1)  # (1,1,embed_size)

        states = None
        for i in range(max_len):
            hiddens, states = self.lstm(inputs, states)  # hiddens: (1,1,hidden)
            outputs = self.linear(hiddens.squeeze(1))  # (1, vocab_size)
            _, predicted = outputs.max(1)  # predicted: (1,)
            sampled_ids.append(predicted.item())
            inputs = self.embed(predicted)  # (1, embed_size)
            inputs = inputs.unsqueeze(1)  # (1,1,embed_size)

            if vocab is not None and predicted.item() == vocab.stoi.get('<EOS>'):
                break

        return sampled_ids

# -----------------------------
# Training / Evaluation helpers
# -----------------------------

def train_one_epoch(encoder, decoder, dataloader, criterion, encoder_optimizer, decoder_optimizer, device):
    encoder.train()
    decoder.train()

    running_loss = 0.0
    for images, captions, lengths in tqdm(dataloader):
        images = images.to(device)
        captions = captions.to(device)

        features = encoder(images)  # (batch, embed_size)

        targets = nn.utils.rnn.pack_padded_sequence(captions, [l for l in lengths], batch_first=True, enforce_sorted=True).data
        # Note: our decoder expects captions without the last token for inputs (we already prepend features inside decoder)
        decoder_optimizer.zero_grad()
        encoder_optimizer.zero_grad()

        outputs = decoder(features, captions[:, :-1], lengths)  # model outputs for all timesteps (excluding last token input)
        loss = criterion(outputs, targets)
        loss.backward()

        decoder_optimizer.step()
        encoder_optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)

# Simple greedy evaluate for single image

def generate_caption(image_path, encoder, decoder, vocab, device, max_len=20):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)

    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        features = encoder(image)
        sampled_ids = decoder.sample(features, max_len=max_len, vocab=vocab, device=device)

    sampled_caption = []
    for wid in sampled_ids:
        word = vocab.itos.get(wid, '<UNK>')
        if word == '<EOS>':
            break
        sampled_caption.append(word)

    sentence = ' '.join(sampled_caption)
    return sentence

# -----------------------------
# Main: argument parsing
# -----------------------------

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.mode == 'train':
        # Build dataset and dataloader
        dataset = CaptionDataset(args.data_dir, args.captions_file)
        vocab = dataset.vocab
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

        encoder = EncoderCNN()
        decoder = DecoderRNN(embed_size=512, hidden_size=512, vocab_size=len(vocab), num_layers=1)

        encoder.to(device)
        decoder.to(device)

        criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi['<PAD>'])
        encoder_optimizer = optim.Adam(encoder.parameters(), lr=args.lr)
        decoder_optimizer = optim.Adam(decoder.parameters(), lr=args.lr)

        for epoch in range(args.epochs):
            loss = train_one_epoch(encoder, decoder, dataloader, criterion, encoder_optimizer, decoder_optimizer, device)
            print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {loss:.4f}")

            # Save checkpoints
            os.makedirs('models', exist_ok=True)
            torch.save({'encoder': encoder.state_dict(), 'decoder': decoder.state_dict(), 'vocab': vocab.stoi}, f'models/checkpoint_epoch_{epoch+1}.pth')

        # final save
        torch.save(encoder.state_dict(), 'models/encoder.pth')
        torch.save({'decoder_state': decoder.state_dict(), 'vocab': vocab.stoi}, 'models/decoder.pth')
        print('Training finished. Models saved to ./models')

    elif args.mode == 'evaluate':
        # load models
        assert args.model_path is not None or (os.path.exists('models/encoder.pth') and os.path.exists('models/decoder.pth')),
        "Specify model_path or have models/encoder.pth & models/decoder.pth present"

        # load vocab
        if args.vocab_path is not None:
            with open(args.vocab_path, 'r') as f:
                stoi = json.load(f)
            vocab = Vocabulary()
            vocab.stoi = stoi
            vocab.itos = {int(k):v for v,k in enumerate(stoi)}  # fallback; user may want to build proper mapping
        else:
            # Try to load from decoder model file
            data = torch.load(args.model_path, map_location=device)
            stoi = data.get('vocab', data.get('vocab_state', None))
            if stoi is None:
                raise RuntimeError('Vocab not found. Provide --vocab_path or a model file containing vocab mapping.')
            vocab = Vocabulary()
            vocab.stoi = stoi
            vocab.itos = {i:w for w,i in stoi.items()}

        encoder = EncoderCNN()
        decoder = DecoderRNN(embed_size=512, hidden_size=512, vocab_size=len(vocab), num_layers=1)

        encoder.to(device)
        decoder.to(device)

        if args.model_path:
            saved = torch.load(args.model_path, map_location=device)
            # Try to load both
            if 'encoder' in saved and 'decoder' in saved:
                encoder.load_state_dict(saved['encoder'])
                decoder.load_state_dict(saved['decoder'])
            elif 'decoder_state' in saved:
                decoder.load_state_dict(saved['decoder_state'])
                encoder.load_state_dict(torch.load('models/encoder.pth', map_location=device))
            else:
                # single file containing decoder only
                decoder.load_state_dict(saved['decoder_state'])
                encoder.load_state_dict(torch.load('models/encoder.pth', map_location=device))

        caption = generate_caption(args.image, encoder, decoder, vocab, device)
        print('Generated caption: ', caption)

    else:
        print('Unknown mode. Choose train or evaluate.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, help='train or evaluate')
    parser.add_argument('--data_dir', type=str, help='images directory for training')
    parser.add_argument('--captions_file', type=str, help='captions JSON file for training')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image', type=str, help='single image path for evaluation')
    parser.add_argument('--model_path', type=str, help='path to saved model (decoder or checkpoint)')
    parser.add_argument('--vocab_path', type=str, help='path to vocab stoi json mapping')

    args = parser.parse_args()
    main(args)
