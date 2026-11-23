import re


METHOD_ORDER = [
    'CC', 'PCC', 'ACC', 'PACC', 'EMQ', 'DyS', 'KDEyML',
    'FSNN', 'FSPL', 'FSMM', 'FSGMM', 'FSGPEM'
]

OPTIMIZED_METHODS = ['FSMM', 'FSPL', 'FSGMM', 'FSGPEM']

VALIDATION_SPLIT_METHODS = {'ACC', 'PACC', 'EMQ', 'DyS', 'KDEyML'}

BINARY_ONLY_METHODS = {'DyS'}


def normalize_method_name(method_name):
    if not method_name:
        return method_name
    return re.split(r'[_-]', method_name, maxsplit=1)[0]


def method_supports_setting(method_name, n_classes, min_class_support):
    method = normalize_method_name(method_name)
    if n_classes > 2 and method in BINARY_ONLY_METHODS:
        return False
    if min_class_support < 2 and method in VALIDATION_SPLIT_METHODS:
        return False
    return True


def filter_methods_by_regex(method_names, include_pattern=None, exclude_pattern=None):
    filtered = list(method_names)

    if include_pattern:
        try:
            include_regex = re.compile(include_pattern)
            filtered = [method for method in filtered if include_regex.search(method)]
        except re.error as exc:
            print(f"Warning: Invalid include regex pattern '{include_pattern}': {exc}")

    if exclude_pattern:
        try:
            exclude_regex = re.compile(exclude_pattern)
            filtered = [method for method in filtered if not exclude_regex.search(method)]
        except re.error as exc:
            print(f"Warning: Invalid exclude regex pattern '{exclude_pattern}': {exc}")

    return filtered


def sort_methods(method_names, method_order=METHOD_ORDER):
    order_index = {method: idx for idx, method in enumerate(method_order)}
    return sorted(method_names, key=lambda method: (order_index.get(method, len(method_order)), method))


def method_sort_key(method_name, method_order=METHOD_ORDER):
    order_index = {method: idx for idx, method in enumerate(method_order)}
    return order_index.get(method_name, len(method_order)), method_name
