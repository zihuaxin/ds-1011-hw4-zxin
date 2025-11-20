import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk

nltk.download("punkt")
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

TOKENIZER = T5TokenizerFast.from_pretrained("google-t5/t5-small")


class T5Dataset(Dataset):
    def __init__(self, data_folder, split):
        """
        Dataset class for performing data processing for the T5 model.

        Uses 'google-t5/t5-small' tokenizer checkpoint to tokenize both
        the encoder and decoder output. Provides the decoder with an extra_id
        token as the beginning of sentence token.

        Args:
            data_folder: Path to the data directory
            split: One of 'train', 'dev', or 'test'
        """
        self.split = split
        self.data_folder = data_folder

        # Initialize T5 tokenizer
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

        # Load and process data
        self.encoder_inputs, self.decoder_targets = self.process_data(
            data_folder, split, self.tokenizer
        )

    def process_data(self, data_folder, split, tokenizer):
        """
        Load and tokenize the data.

        Args:
            data_folder: Path to the data directory
            split: One of 'train', 'dev', or 'test'
            tokenizer: T5Tokenizer instance

        Returns:
            encoder_inputs: List of tokenized natural language queries
            decoder_targets: List of tokenized SQL queries (None for test set)
        """
        # Load natural language queries
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_queries = load_lines(nl_path)

        # Tokenize encoder inputs (natural language queries)
        encoder_inputs = []
        for query in nl_queries:
            # Tokenize and convert to tensor
            tokens = tokenizer(
                query,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=512,
            )
            encoder_inputs.append(tokens["input_ids"].squeeze(0))

        # Load and tokenize decoder targets (SQL queries)
        decoder_targets = None
        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            sql_queries = load_lines(sql_path)

            decoder_targets = []
            for query in sql_queries:
                # Tokenize SQL query
                tokens = tokenizer(
                    query,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,
                    max_length=512,
                )
                decoder_targets.append(tokens["input_ids"].squeeze(0))

        return encoder_inputs, decoder_targets

    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        """
        Get a single data point.

        Returns:
            For train/dev: (encoder_input, decoder_target)
            For test: (encoder_input,)
        """
        encoder_input = self.encoder_inputs[idx]

        if self.split == "test":
            return (encoder_input,)
        else:
            decoder_target = self.decoder_targets[idx]
            return (encoder_input, decoder_target)


def normal_collate_fn(batch):
    """
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    """
    # Unpack batch
    encoder_inputs = [item[0] for item in batch]
    decoder_targets = [item[1] for item in batch]

    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_inputs, batch_first=True, padding_value=PAD_IDX)

    # Create encoder attention mask (1 for real tokens, 0 for padding)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    bos_token_id = TOKENIZER.additional_special_tokens_ids[0]  # extra_id_0

    # Prepare decoder inputs (prepend BOS token)
    decoder_inputs_list = []
    decoder_targets_list = []

    for target_seq in decoder_targets:
        # Decoder input: [BOS, target[0], target[1], ..., target[n-1]]
        decoder_input = torch.cat([torch.tensor([bos_token_id]), target_seq[:-1]])
        decoder_inputs_list.append(decoder_input)

        # Decoder target: [target[0], target[1], ..., target[n]]
        decoder_targets_list.append(target_seq)

    # Pad decoder sequences
    decoder_inputs = pad_sequence(
        decoder_inputs_list, batch_first=True, padding_value=PAD_IDX
    )
    decoder_targets = pad_sequence(
        decoder_targets_list, batch_first=True, padding_value=-100
    )  # -100 is ignored in loss

    # Initial decoder inputs (just the BOS token for generation)
    initial_decoder_inputs = torch.tensor([[bos_token_id]] * len(batch))

    return (
        encoder_ids,
        encoder_mask,
        decoder_inputs,
        decoder_targets,
        initial_decoder_inputs,
    )


def test_collate_fn(batch):
    """
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns:
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    """
    # Unpack batch (test set only returns encoder inputs)
    encoder_inputs = [item[0] for item in batch]

    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_inputs, batch_first=True, padding_value=PAD_IDX)

    # Create encoder attention mask (1 for real tokens, 0 for padding)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # Get BOS token ID for decoder initialization
    bos_token_id = TOKENIZER.additional_special_tokens_ids[0]

    # Initial decoder inputs
    initial_decoder_inputs = torch.tensor([[bos_token_id]] * len(batch))

    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = "data"
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(
        dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn
    )
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")

    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, "r") as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    """
    Load data for LLM prompting experiments (Q6/Q7).

    Returns:
        train_x: List of training natural language queries
        train_y: List of training SQL queries
        dev_x: List of dev natural language queries
        dev_y: List of dev SQL queries
        test_x: List of test natural language queries
    """
    # Load training data
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))

    # Load dev data
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))

    # Load test data (no labels available)
    test_x = load_lines(os.path.join(data_folder, "test.nl"))

    return train_x, train_y, dev_x, dev_y, test_x
