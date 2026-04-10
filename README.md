# SanText (Consolidated Implementation)

Implementation of the ACL-IJCNLP 2021 findings paper: *Differential Privacy for Text Analytics via Natural Text Sanitization*.

This version consolidates all utilities, initialization, and core algorithms into a single, reusable class: `SanTextProcessor`.

## Quick Start

### 1. Requirements

```sh
pip install -r requirements.txt
```

### 2. Prepare data

Required files:
- `data/SST-2/train.tsv`
- `data/SST-2/dev.tsv`
- `data/glove.840B.300d.txt` (GloVe embeddings)

Download helper:

```sh
./download.sh
```

If GloVe is not downloaded by the script in your setup, get it from the
[Stanford GloVe page](https://nlp.stanford.edu/projects/glove/).

## Usage
### The `SanTextProcessor` Class

The processor handles vocabulary building, embedding initialization, and sanitization logic.

### Example Usage: Serial and Parallel Processing

```python
from SanTextProcessor import SanTextProcessor

# Initialize (loads GloVe/BERT and builds probability matrix once)
proc = SanTextProcessor(
    method='SanText_plus', 
    epsilon=1.0, 
    embedding_type='glove'
)

# Optional: Build vocab and initialize embeddings from file
vocab, words, s_words, s_map = proc.build_vocab_from_file("./data/SST-2/")
proc.initialize_embeddings(vocab, s_map)

# Sanitize a single string
text = "The movie was wonderful but the acting was bad."
print(proc.sanitize_sentence(text))

# Sanitize a batch (Parallel)
texts = ["I love this.", "I hate that."]
results = proc.process_batch(texts, num_threads=4)
```

### Key parameters

- `method`: `SanText` or `SanText_plus`
- `epsilon`: privacy parameter
- `p`: for `SanText_plus` only, probability of sanitizing non-sensitive words
- `sensitive_percentage`: fraction of vocabulary treated as sensitive
- `embedding_type`: `glove` or `bert`

## Notes

 - **Caching**: The first run generates vocab_cache.pkl to skip vocabulary processing in future sessions.
 - **Batching**: Use process_batch() for large datasets to utilize multi-core CPU parallelization.
 - **Initialization**: Changing epsilon requires re-calculating the probability matrix; for best performance, instantiate a new processor for each privacy parameter being used.

## Citation
If you use this code, please cite the original authors:

```bibtex
@inproceedings{yue-etal-2021-differential,
  title={Differential Privacy for Text Analytics via Natural Text Sanitization},
  author={Yue, Xiang and Du, Minghao and Wang, Tianhao and Li, Yulong and Hsieh, Cho-Jui},
  booktitle={Findings of ACL-IJCNLP},
  year={2021}
}
```