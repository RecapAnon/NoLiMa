"""Check a CLIProxy installation and its configuration before a benchmark run.

Reads the proxy's client settings, verifies the installed binary, attests the
route of every selected model, and runs ``doctor``. The registry and corpus
come from run_benchmark.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import textwrap
from collections.abc import Iterable
from pathlib import Path

import httpx
import yaml

from . import run_benchmark as rb
from .benchmark_common import (
    file_sha256,
    reasoning_marker_headers,
    sha256_json,
    validate_proxy_key,
    validate_proxy_url,
)

CLIPROXY_DEFAULT_PORT = 8317
# The client key in cliproxy.example.yaml, which a copied configuration must replace.
EXAMPLE_CLIENT_KEY = "REPLACE_WITH_A_LONG_RANDOM_LOCAL_KEY"


def load_cliproxy_config(config_path: Path) -> dict:
    config_path = config_path.expanduser()
    if not config_path.is_file():
        raise RuntimeError("CLIProxy configuration is missing or is not a regular file")
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        # YAML diagnostics may contain the line holding an upstream secret.
        raise RuntimeError("Cannot parse CLIProxy configuration") from None
    if not isinstance(config, dict):
        raise RuntimeError("CLIProxy configuration must contain a YAML mapping")
    return config


def cliproxy_client_key(config: dict) -> str:
    """Return the first client key a v8 or v7 CLIProxy configuration accepts."""
    access = config.get("access", {})
    if not isinstance(access, dict):
        raise RuntimeError("CLIProxy access or server configuration is malformed")
    # Since v8 the top-level api-keys mapping holds upstream provider keys.
    keys = access.get("api-keys", config.get("api-keys"))
    if not isinstance(keys, list) or not keys or not isinstance(keys[0], str) or not keys[0]:
        raise RuntimeError("CLIProxy client access key is missing or malformed")
    return keys[0]


def cliproxy_client_url(config: dict) -> str:
    """Return the local URL a v8 or v7 CLIProxy configuration serves."""
    server = config.get("server", {})
    if not isinstance(server, dict):
        raise RuntimeError("CLIProxy access or server configuration is malformed")
    host = server.get("host", config.get("host"))
    port = server.get("port", config.get("port", CLIPROXY_DEFAULT_PORT))
    if host is None:
        host = "127.0.0.1"
    if not isinstance(host, str) or type(port) is not int or not 0 < port < 65536:
        raise RuntimeError("CLIProxy server host or port is malformed")
    host = host.strip()
    if host in ("", "0.0.0.0", "::", "[::]"):
        host = "127.0.0.1"
    # Field by field, as CLIProxy merges them: server.tls.enable wins when present, even as
    # false or null, and the v7 top-level tls.enable applies otherwise.
    scheme = (
        "https" if effective_setting(config, ("server", "tls", "enable"), ("tls", "enable")) is True else "http"
    )
    try:
        return str(httpx.URL(scheme=scheme, host=host, port=port)).rstrip("/")
    except httpx.InvalidURL:
        raise RuntimeError("CLIProxy server host or port is malformed") from None


# Where CLIProxy v8 reads disable-claude-cloak-mode, in its order: the current shared
# field, the earlier v8 OAuth field, then the v7 top-level field.
CLOAK_SETTING_SECTIONS = (("upstream", "claude"), ("oauth", "providers", "claude"), ())


def config_section(config: dict, path: tuple[str, ...]):
    for key in path:
        config = config.get(key) if isinstance(config, dict) else None
    return config


def effective_setting(config: dict, v8_path: tuple[str, ...], v7_path: tuple[str, ...]):
    """Return a setting as CLIProxy v8 reads it.

    Its v8 place wins when present, even as null, and the v7 top-level place applies
    otherwise.
    """
    for path in (v8_path, v7_path):
        parent = config_section(config, path[:-1])
        if isinstance(parent, dict) and path[-1] in parent:
            return parent[path[-1]]
    return None


def config_list(value, label: str) -> list:
    """Return a list setting, reading a missing or null one as empty."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise RuntimeError(f"CLIProxy {label} must be a list")
    return value


def cliproxy_cloak_default(config: dict) -> str:
    """Return the shared cloak setting, which a credential's cloak_mode can override.

    The first spelling present wins, even when it is false or null, as in CLIProxy.
    """
    for path in CLOAK_SETTING_SECTIONS:
        section = config_section(config, path)
        if isinstance(section, dict) and "disable-claude-cloak-mode" in section:
            return "off" if section["disable-claude-cloak-mode"] is True else "on"
    return "on"


# v7 top-level API-key lists; v8 holds the same groups under api-keys.<provider>, and a
# v8 family that is present, even empty, replaces its v7 list.
LEGACY_API_KEY_FAMILIES = (
    "gemini-api-key", "interactions-api-key", "vertex-api-key", "codex-api-key",
    "claude-api-key", "xai-api-key", "meta-api-key", "openai-compatibility",
)


def api_key_credentials(config: dict) -> list[tuple[str, dict, dict]]:
    """Return (provider, source group, settings) for each credential API-key groups route.

    The settings are those it routes by, as CLIProxy's expandV8Groups builds them: a key
    inherits its group's fields, and its own non-null fields win. A v7 list counts only
    while its v8 family is absent.
    """
    credentials = []
    providers = config.get("api-keys")
    if isinstance(providers, dict):
        for provider, groups in providers.items():
            for group in groups if isinstance(groups, list) else []:
                if not isinstance(group, dict):
                    continue
                # OpenAI-compatibility groups route as a whole; other groups route per key,
                # so a group with no keys serves nothing.
                if provider == "openai-compatibility":
                    credentials.append((provider, group, group))
                    continue
                for key in config_list(group.get("keys"), "api-keys group keys"):
                    if isinstance(key, dict):
                        overrides = {field: value for field, value in key.items() if value is not None}
                        credentials.append((provider, group, {**group, **overrides}))
    v8_families = providers if isinstance(providers, dict) else {}
    for family in LEGACY_API_KEY_FAMILIES:
        provider = family.removesuffix("-api-key")
        if provider in v8_families or not isinstance(config.get(family), list):
            continue
        credentials += [
            (provider, entry, entry) for entry in config[family] if isinstance(entry, dict)
        ]
    return credentials


def force_model_prefix(config: dict) -> bool:
    return effective_setting(config, ("routing", "force-model-prefix"), ("force-model-prefix",)) is True


def served_model_names(settings: dict, force_prefix: bool) -> set[str]:
    """Return the client model names one credential serves.

    A prefixed credential serves prefix/name, and also the bare name unless
    force-model-prefix is set.
    """
    prefix = settings.get("prefix") or ""
    names = set()
    for model in config_list(settings.get("models"), "api-keys models"):
        if not isinstance(model, dict):
            continue
        name = model.get("alias") or model.get("name")
        if not isinstance(name, str) or not name:
            continue
        if prefix:
            names.add(f"{prefix}/{name}")
        if not (prefix and force_prefix):
            names.add(name)
    return names


def api_key_model_names(config: dict) -> set[str]:
    """Return the client model names that API-key groups serve.

    CLIProxy merges these with the OAuth aliases in one request routing, so a name here
    can be answered through an API key.
    """
    force_prefix = force_model_prefix(config)
    return {
        name
        for _provider, _group, settings in api_key_credentials(config)
        for name in served_model_names(settings, force_prefix)
    }


def export_cliproxy_client_settings(config_path: Path) -> None:
    """Fill unset CLIPROXY_BASE_URL and CLIPROXY_API_KEY from the proxy's configuration."""
    readers = {"CLIPROXY_BASE_URL": cliproxy_client_url, "CLIPROXY_API_KEY": cliproxy_client_key}
    unset = [variable for variable in readers if not os.environ.get(variable)]
    if not unset:
        return
    config = load_cliproxy_config(config_path)
    # Only the values the environment leaves unset are read, so one it replaces is not checked.
    values = {variable: readers[variable](config) for variable in unset}
    os.environ.update(values)


def proxy_settings() -> tuple[str, str]:
    base_url = os.environ.get("CLIPROXY_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("CLIPROXY_API_KEY", "")
    if not base_url or not api_key:
        raise RuntimeError("CLIPROXY_BASE_URL and CLIPROXY_API_KEY must both be set")
    validate_proxy_url(base_url, "CLIPROXY_BASE_URL")
    validate_proxy_key(api_key, "CLIPROXY_API_KEY")
    if api_key == EXAMPLE_CLIENT_KEY:
        raise RuntimeError(
            "CLIPROXY_API_KEY is the example configuration's placeholder; replace it with "
            "a long random key"
        )
    return base_url, api_key


def proxy_model_ids(base_url: str, api_key: str) -> set[str]:
    with httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        # Proxy variables in the environment must not route the key off loopback.
        trust_env=False,
        follow_redirects=False,
    ) as client:
        response = client.get("/v1/models")
        response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or any(
        isinstance(entry, dict) and not isinstance(entry.get("id"), (str, type(None)))
        for entry in data
    ):
        raise RuntimeError("CLIProxy /v1/models returned a malformed payload")
    return {entry["id"] for entry in data if isinstance(entry, dict) and entry.get("id")}


def expected_alias_section(registry: dict | None = None) -> dict[str, list[dict]]:
    registry = registry or rb.REGISTRY
    channels: dict[str, list[dict]] = {}
    for binding in registry["transport_bindings"]["cliproxy"].values():
        template = registry["transport_templates"][binding["transport_template"]]
        channel = template["provider_channel"]
        entry = {
            "name": binding["provider_route"],
            "alias": binding["client_alias"],
        }
        channels.setdefault(channel, []).append(entry)
    return channels


def render_alias_block(registry: dict | None = None) -> str:
    payload = {"model-alias": expected_alias_section(registry)}
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).rstrip()
    return textwrap.indent(
        "# BEGIN GENERATED NOLIMA ALIASES\n"
        f"{rendered}\n"
        "# END GENERATED NOLIMA ALIASES",
        "  ",
    )


CLOAK_KEY_MODES = {"on": "always", "off": "never"}


def glob_match(pattern: str, value: str) -> bool:
    """Match as CLIProxy's payload rules do: trimmed, case-sensitive, and only * is wild."""
    pattern = pattern.strip()
    if not pattern:
        return False
    expression = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.fullmatch(expression, value.strip(), flags=re.DOTALL) is not None


PAYLOAD_TARGET_FIELDS = ("name", "protocol", "from-protocol", "headers")
# The spellings CLIProxy reads as the Responses protocol in a rule's from-protocol.
RESPONSES_PROTOCOLS = ("responses", "response", "openai-response", "openai-responses")


def payload_target_applies(
    target, names: tuple[str, ...], headers: dict[str, str]
) -> bool | None:
    """Tell whether one target of a payload rule selects the runner's Responses request.

    ``names`` are the model names CLIProxy matches, the provider route and the client
    alias, and ``headers`` the runner's marker headers by lower-case name. None means the
    doctor cannot tell: the target has a condition it does not model.
    """
    if not isinstance(target, dict):
        raise RuntimeError("CLIProxy payload rule is malformed")
    name, protocol, from_protocol = (target.get(field) or "" for field in PAYLOAD_TARGET_FIELDS[:3])
    rule_headers = target.get("headers") or {}
    if not isinstance(rule_headers, dict) or not all(
        isinstance(text, str) for text in (name, protocol, from_protocol)
    ):
        raise RuntimeError("CLIProxy payload rule is malformed")
    if not any(glob_match(name, candidate) for candidate in names):
        return False
    if protocol.strip() and protocol.strip().lower() != "codex":
        return False
    if from_protocol.strip() and from_protocol.strip().lower() not in RESPONSES_PROTOCOLS:
        return False
    unknown = any(value for field, value in target.items() if field not in PAYLOAD_TARGET_FIELDS)
    for header, pattern in rule_headers.items():
        header = str(header).strip()
        if not header:
            continue
        sent = headers.get(header.lower())
        if sent is None or not isinstance(pattern, str):
            # The HTTP client adds headers of its own, which the doctor does not know.
            unknown = True
        elif not glob_match(pattern, sent):
            return False
    return None if unknown else True


def payload_rule_applies(rule: dict, names: tuple[str, ...], headers: dict[str, str]) -> bool | None:
    verdicts = [
        payload_target_applies(target, names, headers)
        for target in config_list(rule.get("models"), "payload rule models")
    ]
    if True in verdicts:
        return True
    return None if None in verdicts else False


def payload_rules(config: dict, kind: str) -> list[dict]:
    rules = config_list(
        effective_setting(config, ("requests", "payload", kind), ("payload", kind)),
        f"payload {kind} rules",
    )
    if any(not isinstance(rule, dict) for rule in rules):
        raise RuntimeError("CLIProxy payload rule is malformed")
    return rules


def reasoning_paths(params) -> list[str]:
    """Return the parameter paths of a payload rule that reach the reasoning settings."""
    if params is None:
        return []
    if not isinstance(params, (dict, list)):
        raise RuntimeError("CLIProxy payload rule is malformed")
    paths = (str(path).strip() for path in params)
    return [path for path in paths if path.startswith("reasoning")]


def payload_effort_issue(config: dict, spec: dict, effort: str) -> str | None:
    """Return why the proxy would not send a reasoning effort on as the runner asks, or None.

    CLIProxy's Codex route normalizes the effort before its payload rules run, so the runner
    marks its requests with headers and the configuration needs an override rule that puts
    the requested effort back. The rules are read as CLIProxy applies them: overrides in
    order with the last write winning, then raw overrides, then filters. Default rules only
    fill a field the request lacks, and the runner always sends the effort.
    """
    names = (spec["provider_route"], spec["model"])
    headers = {name.lower(): value for name, value in reasoning_marker_headers(effort).items()}
    final = None
    for rule in payload_rules(config, "override"):
        params = rule.get("params")
        paths = reasoning_paths(params)
        if not paths:
            continue
        if not isinstance(params, dict):
            raise RuntimeError("CLIProxy payload rule is malformed")
        applies = payload_rule_applies(rule, names, headers)
        if applies is False:
            continue
        if applies is None:
            return "an override rule that sets reasoning has a condition the doctor cannot judge"
        values = {str(path).strip(): value for path, value in params.items()}
        whole = values.get("reasoning")
        if paths == ["reasoning.effort"]:
            final = values["reasoning.effort"]
        elif paths == ["reasoning"] and isinstance(whole, dict) and set(whole) == {"effort"}:
            final = whole["effort"]
        else:
            return "an override rule changes reasoning settings other than the effort"
    for kind in ("override-raw", "filter"):
        for rule in payload_rules(config, kind):
            if (
                reasoning_paths(rule.get("params"))
                and payload_rule_applies(rule, names, headers) is not False
            ):
                return f"a rule under {kind} changes the reasoning settings"
    if final is None:
        return "no override rule restores it on the runner's marked requests"
    if final != effort:
        return f"the override rules set it to {final!r}"
    return None


def proxy_config_warnings(config: dict) -> list[str]:
    """Return the settings that let the proxy change what a run measures or who reaches it.

    The doctor prints them and goes on: none of them changes a request by itself.
    """
    warnings = []
    retry = effective_setting(config, ("routing", "retry", "request-retry"), ("request-retry",))
    if retry is not None and (type(retry) is not int or retry != 0):
        warnings.append("request-retry is not 0, so the proxy repeats requests on its own")
    credentials = effective_setting(
        config, ("routing", "retry", "max-retry-credentials"), ("max-retry-credentials",)
    )
    if type(credentials) is not int or credentials != 1:
        warnings.append(
            "max-retry-credentials is not 1, so a failed request can move to another credential"
        )
    quota = config.get("quota-exceeded")
    for switch in ("switch-project", "switch-preview-model"):
        if isinstance(quota, dict) and quota.get(switch):
            warnings.append(
                f"quota-exceeded.{switch} is on, so a request over quota is answered elsewhere"
            )
    host = effective_setting(config, ("server", "host"), ("host",))
    if host is None or (isinstance(host, str) and host.strip() in ("", "0.0.0.0", "::", "[::]")):
        warnings.append(
            "server host is empty or a wildcard, so the proxy listens on every network "
            "interface; set it to 127.0.0.1"
        )
    return warnings


def alias_key(alias: str) -> str:
    """Fold an alias the way a lenient reader would, so near-duplicates are seen together."""
    return alias.strip().casefold()


def attest_cliproxy_bindings(
    config_path: Path,
    models: Iterable[str],
    route: str = "subscription",
    cloak: str | None = None,
    *,
    config: dict | None = None,
) -> dict:
    """Verify selected registry bindings against a local CLIProxy configuration.

    The returned payload is deliberately safe to persist: it contains only the
    selected canonical identities and their public route bindings. The local
    path, API keys, OAuth paths, and all unrelated configuration are discarded.
    """
    config = load_cliproxy_config(config_path) if config is None else config
    oauth = config.get("oauth", {})
    if not isinstance(oauth, dict):
        raise RuntimeError("CLIProxy OAuth configuration must be a mapping")
    alias_sections = oauth.get(
        "model-alias", config.get("oauth-model-alias", {})
    )
    if not isinstance(alias_sections, dict):
        raise RuntimeError("CLIProxy configuration has no oauth-model-alias mapping")

    # Every alias under its folded form, as (channel, target, alias as written). Only the
    # selected models' aliases are judged, so an entry no selected model uses, even a
    # malformed or repeated one, does not stop a run.
    configured: dict[str, list[tuple[str, object, str]]] = {}
    for channel, entries in alias_sections.items():
        if not isinstance(channel, str) or not isinstance(entries, list):
            continue
        for entry in entries:
            alias = entry.get("alias") if isinstance(entry, dict) else None
            if isinstance(alias, str) and alias.strip():
                configured.setdefault(alias_key(alias), []).append(
                    (channel, entry.get("name"), alias)
                )

    claude_selected = any(
        rb.MODEL_VARIANTS[name]["api_provider"] == "cliproxy-anthropic" for name in models
    )
    if cloak is not None and not claude_selected:
        raise RuntimeError("--cloak only applies to Claude models")
    if route == "api":
        if cloak is None:
            raise RuntimeError("--route api needs --cloak on or --cloak off")
        bindings = attest_cliproxy_api_group(config, models, cloak, configured)
        return {
            "sha256": sha256_json(bindings, separators=(",", ":")),
            "bindings": bindings,
            "cloak_default": cloak,
        }
    cloak_default = cliproxy_cloak_default(config)
    if cloak is not None and cloak != cloak_default:
        raise RuntimeError(
            f"--cloak {cloak} does not match the proxy's Claude cloak default ({cloak_default}). "
            "That setting is shared by every Claude model, so change it with nothing running"
        )

    shared = api_key_model_names(config)
    bindings = []
    for model_name in sorted(set(models)):
        spec = rb.MODEL_VARIANTS[model_name]
        if spec["model"] in shared:
            raise RuntimeError(
                f"CLIProxy alias {spec['model']} is also served by an API-key group, "
                "so a subscription run could be answered through an API key"
            )
        expected = (spec["provider_channel"], spec["provider_route"])
        entries = configured.get(alias_key(spec["model"]), [])
        if not any(alias == spec["model"] for _channel, _target, alias in entries):
            raise RuntimeError(f"CLIProxy configuration is missing alias {spec['model']}")
        # A second entry that differs only by case or surrounding spaces counts as a repeat.
        if len(entries) > 1:
            raise RuntimeError(f"CLIProxy alias is configured more than once: {spec['model']}")
        actual = entries[0][:2]
        if actual != expected:
            raise RuntimeError(
                f"CLIProxy alias {spec['model']} resolves to {actual[0]}/{actual[1]}, "
                f"expected {expected[0]}/{expected[1]}"
            )
        if expected[0] == "antigravity" and effective_setting(
            config,
            ("oauth", "providers", "antigravity", "sensitive-words"),
            ("antigravity", "sensitive-words"),
        ):
            raise RuntimeError(
                "CLIProxy antigravity sensitive-words is set, which rewrites the system "
                f"instruction sent for {spec['model']}"
            )
        if spec.get("cliproxy_payload_override"):
            efforts = {
                policy["effort"]
                for policy in spec["reasoning_policy"].values()
                if policy.get("effort")
            }
            for effort in sorted(efforts):
                issue = payload_effort_issue(config, spec, effort)
                if issue:
                    raise RuntimeError(
                        f"CLIProxy payload rules for {spec['model']} at reasoning effort "
                        f"{effort}: {issue}"
                    )
        bindings.append(
            {
                "model_id": model_name,
                "binding_id": spec["binding_id"],
                "provider_channel": expected[0],
                "client_alias": spec["model"],
                "provider_route": expected[1],
            }
        )
    return {
        "sha256": sha256_json(bindings, separators=(",", ":")),
        "bindings": bindings,
        "cloak_default": cloak_default,
    }


def official_anthropic_endpoint(base_url) -> bool:
    """Tell whether a base-url leaves requests on Anthropic's own endpoint.

    CLIProxy reads a missing or empty base-url as the official endpoint.
    """
    if base_url is None:
        return True
    return isinstance(base_url, str) and base_url.rstrip("/") in ("", "https://api.anthropic.com")


def api_group_cloak_mode(group: dict) -> str | None:
    keys = group.get("keys")
    if not isinstance(keys, list) or not keys or not isinstance(keys[0], dict):
        return None
    cloak = keys[0].get("cloak")
    return cloak.get("mode") if isinstance(cloak, dict) else None


def attest_cliproxy_api_group(
    config: dict,
    models: Iterable[str],
    cloak: str,
    oauth_aliases: dict[str, list],
) -> list[dict]:
    """Attest the Claude API-key group for a cloak choice without exposing its secrets.

    Each cloak choice has its own group, so a run picks one without changing
    settings another run may depend on. Only the wire model gets a
    credential-specific prefix. The upstream model and request settings stay fixed.
    """
    providers = config.get("api-keys")
    if not isinstance(providers, dict):
        raise RuntimeError("API-key routing requires CLIProxy v8 provider groups")
    groups = providers.get("claude", [])
    if not isinstance(groups, list) or any(not isinstance(group, dict) for group in groups):
        raise RuntimeError("Claude API-key groups must be a list of mappings")
    mode = CLOAK_KEY_MODES[cloak]
    selected = [group for group in groups if api_group_cloak_mode(group) == mode]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one Claude API-key group with cloak.mode={mode}, found {len(selected)}"
        )
    group = selected[0]
    prefix = group.get("prefix", "")
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", prefix):
        raise RuntimeError("API-key group requires a unique, nonempty model prefix")
    owners = [
        item
        for entries in providers.values()
        if isinstance(entries, list)
        for item in entries
        if isinstance(item, dict) and item.get("prefix") == prefix
    ]
    if len(owners) != 1:
        raise RuntimeError("API-key model prefix is shared by multiple provider groups")
    if not official_anthropic_endpoint(group.get("base-url")):
        raise RuntimeError("API-key route requires the official Anthropic endpoint")
    keys = group["keys"]
    if len(keys) != 1 or not isinstance(keys[0].get("api-key"), str) or not keys[0]["api-key"].strip():
        raise RuntimeError("API-key group must contain exactly one configured key")
    # CLIProxyAPI reads a key's cloak setting from the first group holding that key.
    for other in groups:
        if other is not group and any(
            isinstance(entry, dict) and entry.get("api-key") == keys[0]["api-key"]
            for entry in config_list(other.get("keys"), "api-keys group keys")
        ):
            raise RuntimeError("Each cloak choice needs its own API key")
    # CLIProxy v8 refuses to load a base-url on a key or a fingerprint on a group. Both are
    # refused here as well, so the check does not rest on the proxy's release.
    if not official_anthropic_endpoint(keys[0].get("base-url")):
        raise RuntimeError("API-key route requires the official Anthropic endpoint")
    if group.get("fingerprint-profile") or keys[0].get("fingerprint-profile"):
        raise RuntimeError("API-key route must not inject a CLI fingerprint")
    # The mode alone does not settle what is sent: strict-mode drops the caller's system
    # prompt and sensitive-words rewrites prompt text.
    if keys[0]["cloak"].get("strict-mode") or keys[0]["cloak"].get("sensitive-words"):
        raise RuntimeError("API-key route must not set cloak strict-mode or sensitive-words")
    group_retry, key_retry = group.get("request-retry"), keys[0].get("request-retry", 0)
    if (
        type(group_retry) is not int or group_retry != 0
        or type(key_retry) is not int or key_retry != 0
    ):
        raise RuntimeError("API-key group must set request-retry=0; the runner owns retries")
    if "models" in keys[0] or "prefix" in keys[0]:
        raise RuntimeError("Per-key model or prefix overrides are not supported")
    models_config = group.get("models", [])
    if not isinstance(models_config, list) or any(not isinstance(entry, dict) for entry in models_config):
        raise RuntimeError("API-key model mappings must be a list of mappings")

    credentials = api_key_credentials(config)
    force_prefix = force_model_prefix(config)
    bindings = []
    for model_name in sorted(set(models)):
        spec = rb.MODEL_VARIANTS[model_name]
        if spec["api_provider"] != "cliproxy-anthropic":
            raise RuntimeError("The API-key route only supports Claude models")
        api_alias = f"{spec['model']}-api"
        mappings = [entry for entry in models_config if entry.get("alias") == api_alias]
        if len(mappings) != 1 or mappings[0].get("name") != spec["provider_route"]:
            raise RuntimeError("API-key model mapping differs from the registry binding")
        if mappings[0].get("force-mapping", False):
            raise RuntimeError("API-key mapping must preserve the upstream response model")
        request_model = f"{prefix}/{api_alias}"
        if any(alias_key(alias) in oauth_aliases for alias in (request_model, api_alias)):
            raise RuntimeError("API-key request alias overlaps an OAuth alias")
        # Every other credential, with the prefix and models its key may override.
        for provider, source, settings in credentials:
            if source is group:
                continue
            # Claude credentials differ by prefix, so they may share an alias.
            taken = {request_model} if provider == "claude" else {api_alias, request_model}
            aliases = {
                entry["alias"]
                for entry in config_list(settings.get("models"), "api-keys models")
                if isinstance(entry, dict) and isinstance(entry.get("alias"), str)
            }
            if request_model in served_model_names(settings, force_prefix) or aliases & taken:
                raise RuntimeError("API-key request alias overlaps another API-key credential")
        bindings.append(
            {
                "model_id": model_name,
                "binding_id": spec["binding_id"],
                "provider_channel": spec["provider_channel"],
                "client_alias": spec["model"],
                "provider_route": spec["provider_route"],
                "authentication": "api_key",
                "request_model": request_model,
            }
        )
    return bindings


def release_version_tuple(value: str, *, label: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", value.strip())
    if match is None:
        raise RuntimeError(f"{label} must be a semantic version, got {value!r}")
    return tuple(int(part) for part in match.groups())


def verify_proxy_install(
    binary_path: Path | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, str] | None:
    if expected_sha256 is None:
        expected_sha256 = os.environ.get("CLIPROXY_EXPECTED_SHA256", "").strip() or None
    if binary_path is None:
        configured = os.environ.get("CLIPROXY_BIN", "").strip()
        discovered = (
            configured or shutil.which("cliproxyapi") or shutil.which("cli-proxy-api")
        )
        if not discovered:
            if expected_sha256 is not None:
                raise RuntimeError("A SHA-256 pin requires a CLIProxy binary. Set CLIPROXY_BIN.")
            return None
        binary_path = Path(discovered).expanduser()
    # A bare name would make subprocess search PATH instead of probing the file we hash.
    binary_path = binary_path.resolve()
    if not binary_path.is_file():
        raise RuntimeError(f"Missing CLIProxy binary: {binary_path}")
    # The pin is checked before the binary runs, so a file that fails it is never executed.
    sha256 = file_sha256(binary_path)
    if expected_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise RuntimeError("CLIPROXY_EXPECTED_SHA256 must contain exactly 64 hexadecimal characters")
    if expected_sha256 is not None and sha256.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"CLIProxyAPI SHA-256 mismatch: installed={sha256}, "
            f"expected={expected_sha256.lower()}"
        )
    version_result = subprocess.run(
        [str(binary_path), "--version"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
        check=False,
    )
    version_text = f"{version_result.stdout}\n{version_result.stderr}"
    match = re.search(r"CLIProxyAPI Version:\s*([^,\s]+)", version_text)
    if match is None:
        raise RuntimeError("Could not determine CLIProxyAPI binary version")
    version = match.group(1).removeprefix("v")
    policy = rb.REGISTRY["cliproxy_version_policy"]
    installed = release_version_tuple(version, label="installed CLIProxyAPI version")
    minimum = release_version_tuple(
        policy["minimum"],
        label="CLIProxyAPI minimum version",
    )
    if installed < minimum:
        raise RuntimeError(
            f"CLIProxyAPI version {version} is below the supported minimum "
            f"{rb.proxy_version_policy_label()}"
        )
    return version, sha256


def doctor(
    models: list[str],
    suites: list[str],
    lengths_by_suite: dict[str, tuple[int, ...]],
    cliproxy_config: Path | None = None,
    route: str = "subscription",
    cloak: str | None = None,
) -> dict:
    failures = []
    install = None
    for module in (
        "anthropic", "google.genai", "httpx", "jsonargparse", "langchain_aws", "numpy", "openai",
        "sentencepiece", "tenacity", "tiktoken", "tqdm", "transformers", "vertexai.preview.tokenization", "yaml",
    ):
        try:
            importlib.import_module(module)
            print(f"OK dependency {module}")
        except Exception as error:
            # Incompatible generated protobuf code raises VersionError during import.
            failures.append(f"dependency {module}: {type(error).__name__}: {error}")
    try:
        books = rb.haystack_files()
        for suite, meta in rb.SUITES.items():
            expected = meta["cases"]
            count = len(rb.expanded_case_names(rb.suite_dataset(suite)))
            if count != expected:
                failures.append(f"{suite}: expected {expected} cases, found {count}")
        print(f"OK corpus {len(books)} haystacks and exact suite case counts")
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as error:
        failures.append(f"corpus: {error}")
    for model_name in models:
        model = rb.MODEL_VARIANTS[model_name]
        print(
            f"OK registry {model_name}: {model['tokenizer_type']}/{model['tokenizer_model']} "
            f"x{model['token_count_scale_factor']}, context={model['context_window']:,}"
        )
    try:
        import tiktoken
        from transformers import AutoTokenizer

        raw_counts_by_tokenizer: dict[tuple[str, str], list[int]] = {}
        book_texts = [book.read_text(encoding="utf-8") for book in rb.haystack_files()]
        for model_name in models:
            model = rb.MODEL_VARIANTS[model_name]
            maximum_selected = max(
                length
                for suite in suites
                for length in rb.fitting_lengths(model_name, lengths_by_suite[suite])
            )
            tokenizer_key = (model["tokenizer_type"], model["tokenizer_model"])
            raw_counts = raw_counts_by_tokenizer.get(tokenizer_key)
            if raw_counts is None:
                if model["tokenizer_type"] == "tiktoken":
                    tokenizer = tiktoken.get_encoding(model["tokenizer_model"])
                    raw_counts = [len(tokenizer.encode(text)) for text in book_texts]
                elif model["tokenizer_type"] == "huggingface":
                    tokenizer = AutoTokenizer.from_pretrained(
                        model["tokenizer_model"], use_fast=True
                    )
                    raw_counts = [
                        len(tokenizer.encode(text, add_special_tokens=False, verbose=False))
                        for text in book_texts
                    ]
                else:
                    raise RuntimeError(
                        f"Unsupported registry tokenizer type {model['tokenizer_type']!r}"
                    )
                raw_counts_by_tokenizer[tokenizer_key] = raw_counts
            provider_counts = [
                int(raw_count * model["token_count_scale_factor"])
                for raw_count in raw_counts
            ]
            if min(provider_counts) < maximum_selected:
                failures.append(
                    f"{model_name}: smallest haystack has {min(provider_counts):,} "
                    f"estimated provider tokens, below selected {maximum_selected:,}"
                )
            else:
                print(
                    f"OK corpus capacity {model_name}: "
                    f"minimum={min(provider_counts):,} provider tokens"
                )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        failures.append(f"tokenizer/corpus capacity: {error}")
    try:
        install = verify_proxy_install()
        if install is None:
            print(
                "SKIP local CLIProxy binary attestation: service is externally managed"
            )
        else:
            version, sha256 = install
            print(
                f"OK CLIProxy binary {version} "
                f"({rb.proxy_version_policy_label()}): sha256={sha256}"
            )
            last_tested = rb.REGISTRY["cliproxy_version_policy"]["last_tested"]
            if release_version_tuple(
                version,
                label="installed CLIProxyAPI version",
            ) > release_version_tuple(
                last_tested,
                label="CLIProxyAPI last-tested version",
            ):
                print(
                    f"WARNING CLIProxyAPI {version} is newer than last-tested "
                    f"{last_tested}"
                )
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        failures.append(f"CLIProxy install: {error}")
    try:
        attestation = None
        if cliproxy_config is not None:
            loaded_config = load_cliproxy_config(cliproxy_config)
            for warning in proxy_config_warnings(loaded_config):
                print(f"WARNING CLIProxy {warning}")
            attestation = attest_cliproxy_bindings(
                cliproxy_config, models, route, cloak, config=loaded_config
            )
        if attestation is not None:
            print(
                f"OK CLIProxy route attestation for {len(models)} selected models: "
                f"sha256={attestation['sha256']}"
            )
            if "cloak_default" in attestation and any(
                rb.MODEL_VARIANTS[name]["api_provider"] == "cliproxy-anthropic"
                for name in models
            ):
                print(
                    f"OK Claude API-key route, cloak {attestation['cloak_default']}"
                    if route == "api"
                    else f"OK Claude cloak default: {attestation['cloak_default']} "
                    "(a credential's cloak_mode can override it)"
                )
    except (OSError, RuntimeError, ValueError) as error:
        failures.append(f"CLIProxy route attestation: {error}")
        attestation = None
    try:
        base_url, api_key = proxy_settings()
        available = proxy_model_ids(base_url, api_key)
        aliases = (
            [entry.get("request_model", entry["client_alias"]) for entry in attestation["bindings"]]
            if attestation is not None
            else [rb.MODEL_VARIANTS[name]["model"] for name in models]
        )
        missing = [alias for alias in aliases if alias not in available]
        if missing:
            failures.append(f"CLIProxy aliases missing from /v1/models: {', '.join(missing)}")
        else:
            print(f"OK CLIProxy health and {len(models)} selected aliases")
    except (RuntimeError, httpx.HTTPError, ValueError, json.JSONDecodeError) as error:
        failures.append(f"CLIProxy: {error}")
    if failures:
        raise RuntimeError("Doctor failed:\n  " + "\n  ".join(failures))
    return {"proxy_install": install, "route_attestation": attestation}
