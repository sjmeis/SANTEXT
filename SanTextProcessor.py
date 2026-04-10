import os
import random
import pickle
import logging
import unicodedata
import numpy as np
from tqdm import tqdm
from collections import Counter
from scipy.special import softmax
from sklearn.metrics.pairwise import euclidean_distances
from spacy.lang.en import English
from transformers import BertTokenizer, BertForMaskedLM
from functools import partial
from multiprocessing import Pool, cpu_count

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

class SanTextProcessor:
    def __init__(self, 
                 method='SanText_plus', 
                 epsilon=15.0, 
                 p=0.2, 
                 sensitive_percentage=0.5,
                 embedding_type='glove',
                 bert_path='bert-base-uncased',
                 glove_path='./data/glove.840B.300d.txt',
                 device='cpu'):
        
        self.method = method
        self.epsilon = epsilon
        self.p = p
        self.sensitive_percentage = sensitive_percentage
        self.embedding_type = embedding_type
        self.bert_path = bert_path
        self.glove_path = glove_path
        self.device = device
        
        # Tokenizer initialization
        if self.embedding_type == 'glove':
            self.tokenizer = English()
        else:
            self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
            
        # State variables
        self.word2id = {}
        self.sword2id = {}
        self.id2sword = {}
        self.all_words = []
        self.prob_matrix = None

    @staticmethod
    def word_normalize(text):
        return unicodedata.normalize('NFD', text)

    def build_vocab_from_file(self, data_dir, cache_path="vocab_cache.pkl"):
        """Extracts vocabulary from SST-2 style TSV files."""
        if os.path.exists(cache_path):
            logger.info(f"Loading vocab from cache: {cache_path}")
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        logger.info("Building vocabulary...")
        vocab = Counter()
        for split in ['train', 'dev']:
            path = os.path.join(data_dir, f"{split}.tsv")
            if not os.path.exists(path): continue
            with open(path, 'r', encoding='utf-8') as f:
                next(f) # skip header
                for line in f:
                    text = line.strip().split("\t")[0]
                    tokens = [t.text for t in self.tokenizer(text)] if self.embedding_type == 'glove' \
                             else self.tokenizer.tokenize(text)
                    for t in tokens: vocab[t] += 1
        
        words = [k for k, _ in vocab.most_common()]
        s_count = int(self.sensitive_percentage * len(vocab))
        sensitive_words = words[-s_count - 1:]
        sensitive_mapping = {word: k for k, word in enumerate(sensitive_words)}
        
        data = (vocab, words, sensitive_words, sensitive_mapping)
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)
        return data

    def initialize_embeddings(self, vocab, sensitive_words2id):
        """Loads embeddings and calculates the exponential mechanism probability matrix."""
        all_word_embed = []
        sensitive_word_embed = []
        vocab_set = set(vocab.keys())
        
        if self.embedding_type == 'glove':
            logger.info(f"Loading GloVe: {self.glove_path}")
            with open(self.glove_path, 'r', encoding='utf-8') as f:
                for row in tqdm(f):
                    content = row.rstrip().split(' ')
                    word = self.word_normalize(content[0])
                    if word in vocab_set and word not in self.word2id:
                        emb = [float(i) for i in content[1:]]
                        self.word2id[word] = len(all_word_embed)
                        self.all_words.append(word)
                        all_word_embed.append(emb)
                        if word in sensitive_words2id:
                            self.sword2id[word] = len(sensitive_word_embed)
                            sensitive_word_embed.append(emb)
        else:
            logger.info(f"Loading BERT embeddings: {self.bert_path}")
            model = BertForMaskedLM.from_pretrained(self.bert_path)
            emb_matrix = model.bert.embeddings.word_embeddings.weight.data.cpu().numpy()
            for word, _ in vocab.items():
                if word in self.tokenizer.vocab:
                    idx = self.tokenizer.convert_tokens_to_ids(word)
                    emb = emb_matrix[idx]
                    self.word2id[word] = len(all_word_embed)
                    self.all_words.append(word)
                    all_word_embed.append(emb)
                    if word in sensitive_words2id:
                        self.sword2id[word] = len(sensitive_word_embed)
                        sensitive_word_embed.append(emb)

        self.id2sword = {v: k for k, v in self.sword2id.items()}
        all_word_embed = np.array(all_word_embed, dtype='f')
        sensitive_word_embed = np.array(sensitive_word_embed, dtype='f')
        
        logger.info("Calculating probability matrix...")
        dist = euclidean_distances(all_word_embed, sensitive_word_embed)
        self.prob_matrix = softmax(self.epsilon * (-dist) / 2, axis=1)

    def sanitize_sentence(self, text):
        """Sanitizes a single string based on the chosen method."""
        if self.embedding_type == 'glove':
            tokens = [token.text for token in self.tokenizer(text)]
        else:
            tokens = self.tokenizer.tokenize(text)
            
        new_tokens = []
        for word in tokens:
            if word in self.word2id:
                if self.method == 'SanText' or word in self.sword2id or random.random() <= self.p:
                    # Apply exponential mechanism
                    idx = self.word2id[word]
                    sampling_prob = self.prob_matrix[idx]
                    sample_idx = np.random.choice(len(sampling_prob), 1, p=sampling_prob)[0]
                    new_tokens.append(self.id2sword[sample_idx])
                else:
                    # Keep non-sensitive (SanText+ specific)
                    new_tokens.append(word)
            else:
                # OOV: Random sample from all sensitive words
                new_tokens.append(random.choice(list(self.id2sword.values())))
        
        return " ".join(new_tokens)

    def process_batch(self, texts, num_threads=None):
        """Parallel processing of a list of strings."""
        threads = num_threads or cpu_count()
        with Pool(threads) as pool:
            results = list(tqdm(pool.imap(self.sanitize_sentence, texts), total=len(texts)))
        return results