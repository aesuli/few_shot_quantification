import os
import urllib.request
from contextlib import contextmanager

import numpy as np
import pandas as pd
import quapy as qp

from quapy.data.base import LabelledCollection
from quapy.method.aggregative import ACC, CC, DyS, EMQ, KDEyML, PACC, PCC
from quapy.protocol import APP, UPP
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fsgmmq import FewShotGaussianMixtureModel
from fsgpemq import FewShotClassGaussianPriorEMQuantifier
from fsmmq import FewShotMomentMatching
from fsnnq import FewShotNearestNeighborQuantification
from fsplq import FewShotPseudoLabeling


UCI_BINARY_DATASETS = [
    'balance.1', 'balance.3', 'breast-cancer', 'cmc.1', 'cmc.2', 'cmc.3',
    'ctg.1', 'ctg.2', 'ctg.3', 'haberman', 'ionosphere', 'iris.1', 'iris.2', 'iris.3',
    'pageblocks.5', 'sonar', 'spambase', 'spectf', 'tictactoe', 'transfusion', 'wdbc',
    'wine.1', 'wine.2', 'wine.3', 'wine-q-red', 'wine-q-white', 'yeast',
]
UCI_MULTICLASS_DATASETS = [
    'wine-quality', 'academic-success', 'digits', 'letter', 'abalone', 'obesity', 'nursery',
    'yeast', 'hand_digits', 'satellite', 'shuttle', 'cmc', 'waveform-v1', 'molecular',
    'connect-4', 'chess', 'page_block', 'phishing', 'image_seg', 'hcv',
]

UCI_BINARY_OPTIMIZATION_DATASETS = ['mammographic', 'semeion', 'german']
UCI_MULTICLASS_OPTIMIZATION_DATASETS = ['mhr', 'dry-bean', 'isolet']

TEXT_DATASETS = ['kindle', 'imdb', 'tweeteval']
TEXT_OPTIMIZATION_DATASETS = ['hp']
TEXT_REPRESENTATIONS = ['tfidf', 'bge-base-en-v1.5', 'gte-modernbert-base', 'qwen3-embedding-0.6b']

TWEETEVAL_URL = (
    'https://raw.githubusercontent.com/cardiffnlp/tweeteval/'
    '4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66/datasets/sentiment'
)

DATASET_GROUPS = ['uci_binary', 'uci_multiclass', 'text']


def logistic_regression(random_state=None):
    kwargs = {'class_weight': 'balanced'}
    if random_state is not None:
        kwargs['random_state'] = random_state
    return LogisticRegression(**kwargs)


def validation_split(train_size=None, min_class_support=None):
    if min_class_support is None:
        min_class_support = int(train_size) // 2
    return max(2, min(int(min_class_support), 5))


def build_aggregative_quantifier(method_name, train_size, random_state=None, min_class_support=None):
    classifier = logistic_regression(random_state=random_state)
    val_split = validation_split(train_size=train_size, min_class_support=min_class_support)

    if method_name == 'CC':
        return CC(classifier)
    if method_name == 'ACC':
        return ACC(classifier, val_split=val_split)
    if method_name == 'PCC':
        return PCC(classifier)
    if method_name == 'PACC':
        return PACC(classifier, val_split=val_split)
    if method_name == 'EMQ':
        return EMQ(classifier, exact_train_prev=False, val_split=val_split)
    if method_name == 'DyS':
        return DyS(classifier, val_split=val_split)
    if method_name == 'KDEyML':
        return KDEyML(classifier, val_split=val_split)
    raise ValueError(f'Unknown quantifier method {method_name}')


def build_fspl_quantifier(quantifier_name, train_size, random_state=None):
    normalized_name = quantifier_name if quantifier_name in {'CC', 'ACC', 'PCC', 'PACC', 'EMQ'} else 'CC'
    return normalized_name, build_aggregative_quantifier(
        normalized_name,
        train_size=train_size,
        random_state=random_state,
    )


def build_few_shot_model(method_name, cfg=None, train_size=None, random_state=None):
    cfg = cfg or {}

    if method_name == 'FSNN':
        return FewShotNearestNeighborQuantification()
    if method_name == 'FSMM':
        return FewShotMomentMatching(
            shrinkage=cfg.get('shrinkage', 0.0),
        )
    if method_name == 'FSGMM':
        return FewShotGaussianMixtureModel(
            n_components=int(cfg.get('n_components', 2)),
            random_state=random_state,
        )
    if method_name == 'FSGPEM':
        return FewShotClassGaussianPriorEMQuantifier(
            mean_shrinkage=cfg.get('mean_shrinkage', 0.0),
            var_shrink=cfg.get('var_shrink', 0.0),
            dirichlet_alpha=cfg.get('dirichlet_alpha', 1.0),
            random_state=random_state,
        )
    if method_name == 'FSPL':
        if train_size is None:
            raise ValueError('FSPL requires train_size')
        quantifier_name, quantifier = build_fspl_quantifier(
            cfg.get('quantifier', 'CC'),
            train_size=train_size,
            random_state=random_state,
        )
        return FewShotPseudoLabeling(
            base_classifier=logistic_regression(random_state=random_state),
            quantifier=quantifier,
            sampling=cfg.get('sampling', 'MC'),
            n_pseudo_labels=int(cfg.get('n_pseudo_labels', 10)),
            confidence_threshold=cfg.get('confidence_threshold'),
            max_pseudo_labels_per_class=cfg.get('max_pseudo_labels_per_class'),
        ), quantifier_name
    raise ValueError(f'Unknown method {method_name}')


def few_shot_seed(random_state, sample_idx, n_shots):
    """
    Seed of the few-shot sample sample_idx and of its test samples. All the methods and configurations are
    trained and tested on the same few-shot samples and test samples. n_shots=-1 is the full setup.
    """
    return random_state + 100000 * sample_idx + 1000 * max(n_shots, 0) + 7


def sample_few_shot(train, n_shots, seed=None):
    rng = np.random.RandomState(seed) if seed is not None else np.random
    X, y = train.Xy
    indices = []

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        sampled_indices = rng.choice(label_indices, size=min(n_shots, len(label_indices)), replace=False)
        indices.extend(sampled_indices.tolist())

    indices = np.array(indices, dtype=int)
    rng.shuffle(indices)
    return qp.data.LabelledCollection(X[indices], y[indices], classes=train.classes_)


def evaluation_protocol(test, repeats, random_state=0):
    """
    APP for binary datasets: `repeats` test samples for each of the 21 prevalence values of the positive class.
    For multiclass datasets, the variant of APP based on the Kraemer algorithm (UPP in QuaPy): `repeats` test
    samples with prevalence vectors drawn uniformly at random from the simplex.
    The size of the test samples is qp.environ['SAMPLE_SIZE'].
    """
    if test.n_classes == 2:
        return APP(test, n_prevalences=21, repeats=repeats, random_state=random_state)
    return UPP(test, repeats=repeats, random_state=random_state)


# Datasets

def uci_dataset_name(name, multiclass=False):
    return f'uci_multiclass_{name}' if multiclass else f'uci_{name}'


def text_dataset_name(name, representation):
    prefix = 'tweeteval' if name == 'tweeteval' else f'review_{name}'
    return f'{prefix}__{representation}'


def dataset_group(dataset_name):
    if dataset_name.startswith('uci_multiclass_'):
        return 'uci_multiclass'
    if dataset_name.startswith('uci_'):
        return 'uci_binary'
    return 'text'


def _standardize(train, test):
    scaler = StandardScaler()
    return (
        LabelledCollection(scaler.fit_transform(train.X), train.y, classes=train.classes_),
        LabelledCollection(scaler.transform(test.X), test.y, classes=train.classes_),
    )


def load_uci_binary(name):
    dataset = qp.datasets.fetch_UCIBinaryDataset(name, standardize=False)
    return _standardize(*dataset.train_test)


@contextmanager
def _quapy_multiclass_fixes():
    """
    Fixes needed to load the UCI multiclass datasets with QuaPy 0.2.3:
    - np.in1d has been removed in NumPy 2;
    - datasets cached by older QuaPy versions have `_index` instead of `index`;
    - categorical features are one-hot encoded (QuaPy 0.2.3 converts them directly to float).
    """
    original_counts = LabelledCollection.counts
    original_fetch_ucirepo = qp.datasets._fetch_ucirepo
    had_in1d = hasattr(np, 'in1d')

    def counts(collection):
        if hasattr(collection, 'index'):
            return original_counts(collection)
        index = getattr(collection, '_index', None)
        if index is None:
            index = {c: np.flatnonzero(collection.labels == c) for c in collection.classes_}
        return np.asarray([len(index[c]) for c in collection.classes_])

    def fetch_ucirepo(*args, **kwargs):
        resource = original_fetch_ucirepo(*args, **kwargs)
        dataset_id = kwargs.get('id', args[0] if args else None)
        if dataset_id == 158:  # this dataset already encodes its categorical features
            return resource
        features = resource.data.features
        categorical = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
        if categorical:
            resource.data.features = pd.get_dummies(features, columns=categorical, drop_first=True, dtype=np.float64)
        return resource

    LabelledCollection.counts = counts
    qp.datasets._fetch_ucirepo = fetch_ucirepo
    if not had_in1d:
        np.in1d = np.isin
    try:
        yield
    finally:
        LabelledCollection.counts = original_counts
        qp.datasets._fetch_ucirepo = original_fetch_ucirepo
        if not had_in1d:
            delattr(np, 'in1d')


def load_uci_multiclass(name):
    with _quapy_multiclass_fixes():
        collection = qp.datasets.fetch_UCIMulticlassLabelledCollection(
            name, min_class_support=100, standardize=False
        )
    train_prop = 0.7
    if int(len(collection) * train_prop) > 25000:
        train_prop = 25000 / len(collection)
    train, test = collection.split_stratified(train_prop, random_state=0)
    return _standardize(train, test)


def _load_tweeteval_texts():
    """
    TweetEval sentiment, train and test splits (the validation split is not used).
    Labels: 0 negative, 1 neutral, 2 positive; neutral tweets are removed, positive is class 1.
    """
    folder = os.path.join(qp.datasets.get_quapy_home(), 'tweeteval', 'sentiment')
    os.makedirs(folder, exist_ok=True)
    collections = []
    for split in ('train', 'test'):
        files = {}
        for kind in ('text', 'labels'):
            path = os.path.join(folder, f'{split}_{kind}.txt')
            if not os.path.exists(path):
                urllib.request.urlretrieve(f'{TWEETEVAL_URL}/{split}_{kind}.txt', path)
            with open(path, encoding='utf-8') as f:
                files[kind] = f.read()
        texts = files['text'].split('\n')
        if texts and texts[-1] == '':
            texts.pop()
        labels = np.asarray(files['labels'].split(), dtype=int)
        keep = labels != 1
        collections.append(
            LabelledCollection(np.asarray(texts, dtype=object)[keep], (labels[keep] == 2).astype(int), classes=[0, 1])
        )
    return tuple(collections)


def load_text_raw(name):
    if name == 'tweeteval':
        return _load_tweeteval_texts()
    return qp.datasets.fetch_reviews(name, tfidf=False).train_test


def load_text_dataset(name, representation='tfidf'):
    if representation == 'tfidf':
        if name == 'tweeteval':
            from quapy.data.preprocessing import reduce_columns, text2tfidf
            data = qp.data.Dataset(*load_text_raw(name))
            text2tfidf(data, inplace=True)
            reduce_columns(data, min_df=5, inplace=True)
            return data.train_test
        return qp.datasets.fetch_reviews(name, tfidf=True, min_df=5).train_test

    from text_embeddings import load_or_compute_embeddings
    train, test = load_text_raw(name)
    train_X, test_X = load_or_compute_embeddings(name, train.instances, test.instances, representation)
    return (
        LabelledCollection(train_X, train.labels, classes=train.classes_),
        LabelledCollection(test_X, test.labels, classes=train.classes_),
    )


def uci_dataset_loaders(multiclass=False, optimization=False):
    if multiclass:
        names = UCI_MULTICLASS_OPTIMIZATION_DATASETS if optimization else UCI_MULTICLASS_DATASETS
        loader = load_uci_multiclass
    else:
        names = UCI_BINARY_OPTIMIZATION_DATASETS if optimization else UCI_BINARY_DATASETS
        loader = load_uci_binary
    return [(uci_dataset_name(name, multiclass), lambda name=name: loader(name)) for name in names]


def text_dataset_loaders(representations=TEXT_REPRESENTATIONS, optimization=False):
    names = TEXT_OPTIMIZATION_DATASETS if optimization else TEXT_DATASETS
    return [
        (text_dataset_name(name, representation), lambda name=name, representation=representation: load_text_dataset(name, representation))
        for name in names
        for representation in representations
    ]


def benchmark_dataset_loaders():
    """UCI evaluation datasets of the main experiments: binary, then multiclass."""
    return uci_dataset_loaders(multiclass=False) + uci_dataset_loaders(multiclass=True)


def optimization_dataset_loaders():
    """Optimization datasets: three binary and three multiclass UCI datasets, Review HP with TF-IDF."""
    return (
        uci_dataset_loaders(multiclass=False, optimization=True)
        + uci_dataset_loaders(multiclass=True, optimization=True)
        + text_dataset_loaders(representations=['tfidf'], optimization=True)
    )


def iter_datasets(loaders, dataset_name=''):
    """Yields (name, (train, test)), optionally only for the dataset dataset_name."""
    for name, loader in loaders:
        if dataset_name and name != dataset_name:
            continue
        yield name, loader()


def iter_benchmark_datasets():
    return iter_datasets(benchmark_dataset_loaders())
