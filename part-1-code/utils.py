import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    qwerty_neighbors = {
        'a': ['q', 's', 'w', 'z'], 'b': ['v', 'g', 'h', 'n'],
        'c': ['x', 'd', 'f', 'v'], 'd': ['s', 'e', 'f', 'c', 'x'],
        'e': ['w', 's', 'd', 'r'], 'f': ['d', 'r', 'g', 'v', 'c'],
        'g': ['f', 't', 'h', 'b', 'v'], 'h': ['g', 'y', 'j', 'n', 'b'],
        'i': ['u', 'j', 'k', 'o'], 'j': ['h', 'u', 'k', 'n', 'm'],
        'k': ['j', 'i', 'l', 'm'], 'l': ['k', 'o', 'p'],
        'm': ['n', 'j', 'k'], 'n': ['b', 'h', 'j', 'm'],
        'o': ['i', 'k', 'l', 'p'], 'p': ['o', 'l'],
        'q': ['w', 'a'], 'r': ['e', 'd', 'f', 't'],
        's': ['a', 'w', 'd', 'x', 'z'], 't': ['r', 'f', 'g', 'y'],
        'u': ['y', 'h', 'j', 'i'], 'v': ['c', 'f', 'g', 'b'],
        'w': ['q', 'a', 's', 'e'], 'x': ['z', 's', 'd', 'c'],
        'y': ['t', 'g', 'h', 'u'], 'z': ['a', 's', 'x']
    }

    text = example["text"]
    tokens = word_tokenize(text)
    transformed_tokens = []

    for token in tokens:
        rand_val = random.random()

        if rand_val < 0.55 and len(token) > 2:
            token_lower = token.lower()
            char_idx = random.randint(0, len(token_lower) - 1)
            if token_lower[char_idx] in qwerty_neighbors:
                token_chars = list(token_lower)
                token_chars[char_idx] = random.choice(qwerty_neighbors[token_lower[char_idx]])
                token = ''.join(token_chars)

        elif rand_val < 0.85:
            synsets = wordnet.synsets(token)
            if synsets:
                lemmas = synsets[0].lemmas()
                if len(lemmas) > 1:
                    synonyms = [l.name().replace('_', ' ') for l in lemmas if l.name().lower() != token.lower()]
                    if synonyms:
                        token = random.choice(synonyms)

        transformed_tokens.append(token)

    example["text"] = TreebankWordDetokenizer().detokenize(transformed_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
