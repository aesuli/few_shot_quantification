import os

import numpy as np


EMBEDDING_MODELS = {
    'bge-base-en-v1.5': {
        'model_id': 'BAAI/bge-base-en-v1.5',
        'revision': 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
        'padding_side': 'right',
    },
    'gte-modernbert-base': {
        'model_id': 'Alibaba-NLP/gte-modernbert-base',
        'revision': 'e7f32e3c00f91d699e8c43b53106206bcc72bb22',
        'padding_side': 'right',
    },
    'qwen3-embedding-0.6b': {
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'padding_side': 'left',
    },
}

MAX_SEQUENCE_LENGTH = 512
EMBEDDINGS_DIR = './embeddings'


def load_encoder(representation, device=None):
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            'computing the embeddings requires the packages in requirements-embeddings.txt'
        ) from exc

    model = EMBEDDING_MODELS[representation]
    encoder = SentenceTransformer(
        model['model_id'],
        revision=model['revision'],
        device=device,
        model_kwargs={'torch_dtype': torch.float32},
    )
    encoder.max_seq_length = MAX_SEQUENCE_LENGTH
    encoder.tokenizer.padding_side = model['padding_side']
    encoder.tokenizer.truncation_side = 'right'
    return encoder


def embed_texts(encoder, texts, batch_size=16):
    embeddings = encoder.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def load_or_compute_embeddings(dataset_name, train_texts, test_texts, representation,
                               embeddings_dir=EMBEDDINGS_DIR, device=None, batch_size=16):
    """
    Returns the embeddings of the training and test texts, computing them on the first call
    and caching them in embeddings_dir/<dataset_name>/<representation>/{train,test}.npy
    """
    if representation not in EMBEDDING_MODELS:
        raise ValueError(f'Unknown representation {representation}')

    cache_dir = os.path.join(embeddings_dir, dataset_name, representation)
    paths = {split: os.path.join(cache_dir, f'{split}.npy') for split in ('train', 'test')}
    if all(os.path.exists(path) for path in paths.values()):
        return np.load(paths['train']), np.load(paths['test'])

    print(f'Computing {representation} embeddings for {dataset_name}')
    encoder = load_encoder(representation, device=device)
    os.makedirs(cache_dir, exist_ok=True)
    embeddings = {}
    for split, texts in (('train', train_texts), ('test', test_texts)):
        embeddings[split] = embed_texts(encoder, texts, batch_size=batch_size)
        np.save(paths[split], embeddings[split])
    return embeddings['train'], embeddings['test']
