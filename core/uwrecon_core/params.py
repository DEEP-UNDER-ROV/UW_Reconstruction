import copy
import re
from pathlib import Path

import yaml


class _Loader(yaml.SafeLoader):
    pass


# PyYAML reads 1e-3 as a string, learning rates need it as a float.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


class _Dumper(yaml.SafeDumper):
    pass


def _represent_list(dumper, data):
    is_flat = all(not isinstance(item, (dict, list)) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=is_flat)


_Dumper.add_representer(list, _represent_list)


def parse_value(text):
    try:
        return yaml.load(text, Loader=_Loader)
    except yaml.YAMLError:
        return text


def read_yaml(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=_Loader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class Params:
    def __init__(self, tree=None):
        self.tree = copy.deepcopy(tree) if tree else {}

    @classmethod
    def from_file(cls, path):
        return cls(read_yaml(path))

    def has(self, name):
        node = self.tree
        for key in name.split("."):
            if not isinstance(node, dict) or key not in node:
                return False
            node = node[key]
        return True

    def get(self, name, default=None):
        node = self.tree
        for key in name.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return copy.deepcopy(node)

    def require(self, name):
        if not self.has(name):
            raise KeyError(f"missing parameter: {name}")
        return self.get(name)

    def set(self, name, value):
        keys = name.split(".")
        node = self.tree
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value

    def sub(self, name):
        node = self.get(name, {})
        if not isinstance(node, dict):
            raise ValueError(f"{name} is a value, not a group")
        return Params(node)

    def merge(self, other):
        other_tree = other.tree if isinstance(other, Params) else other
        return Params(merge(self.tree, other_tree))

    def flat(self):
        result = {}
        self._flatten(self.tree, "", result)
        return result

    def _flatten(self, node, prefix, result):
        for key, value in node.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                self._flatten(value, name, result)
            else:
                result[name] = value

    def to_yaml(self):
        return yaml.dump(self.tree, Dumper=_Dumper, sort_keys=False, default_flow_style=False)

    def dump(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")


def apply_override(params, setting):
    name, separator, raw = setting.partition("=")
    if not separator or not name:
        raise ValueError(f"override must look like a.b.c=value, got {setting!r}")
    params.set(name.strip(), parse_value(raw.strip()))


def resolve_file(file_name, param_dir):
    path = Path(file_name)
    if path.is_absolute():
        return path
    return Path(param_dir) / path


def load(config_files, param_dir, overrides=()):
    params = Params()
    for file_name in config_files:
        params = params.merge(Params.from_file(resolve_file(file_name, param_dir)))
    for setting in overrides:
        apply_override(params, setting)
    return params
