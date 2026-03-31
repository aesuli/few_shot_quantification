import numpy as np
import quapy as qp

from quapy.method.aggregative import ACC, CC, DyS, EMQ, KDEyML, PACC, PCC
from quapy.protocol import LabelledCollection
from sklearn.linear_model import LogisticRegression

from fsgmmq import FewShotGaussianMixtureModel
from fsgpemq import FewShotClassGaussianPriorEMQuantifier
from fsmmq import FewShotMomentMatching
from fsnnq import FewShotNearestNeighborQuantification
from fsplq import FewShotPseudoLabeling


def logistic_regression(random_state=None):
    kwargs = {'class_weight': 'balanced'}
    if random_state is not None:
        kwargs['random_state'] = random_state
    return LogisticRegression(**kwargs)


def validation_split(train_size):
    return max(2, min(train_size // 2, 5))


def build_aggregative_quantifier(method_name, train_size, random_state=None):
    classifier = logistic_regression(random_state=random_state)
    val_split = validation_split(train_size)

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
        ), quantifier_name
    raise ValueError(f'Unknown method {method_name}')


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
    return qp.data.LabelledCollection(X[indices], y[indices])


def iter_benchmark_datasets():
    yield 'uci_ctg.1', qp.datasets.fetch_UCIBinaryDataset('ctg.1').train_test
    yield 'uci_pageblocks.5', qp.datasets.fetch_UCIBinaryDataset('pageblocks.5').train_test
    yield 'uci_spambase', qp.datasets.fetch_UCIBinaryDataset('spambase').train_test
    yield 'uci_wine-q-white', qp.datasets.fetch_UCIBinaryDataset('wine-q-white').train_test
    yield 'review_kindle', qp.datasets.fetch_reviews('kindle', tfidf=True, min_df=5).train_test
    yield 'review_hp', qp.datasets.fetch_reviews('hp', tfidf=True, min_df=5).train_test
    yield 'review_imdb', qp.datasets.fetch_reviews('imdb', tfidf=True, min_df=5).train_test

    dataset = qp.datasets.fetch_twitter('semeval16', min_df=5).train_test
    mapping = {0: 0, 1: 0, 2: 1}
    remapped = (
        LabelledCollection(
            dataset[0].instances,
            np.array([mapping[label] for label in dataset[0].labels]),
        ),
        LabelledCollection(
            dataset[1].instances,
            np.array([mapping[label] for label in dataset[1].labels]),
        ),
    )
    yield 'twitter_semeval16', remapped


def get_tuning_datasets():
    return {
        'hp': qp.datasets.fetch_reviews('hp', tfidf=True, min_df=5).train_test,
        'ctg.1': qp.datasets.fetch_UCIBinaryDataset('ctg.1').train_test,
    }
