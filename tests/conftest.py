from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chrysa.llm.catalog import _reset_catalog_cache

SAMPLE_MODELS_DEV: dict[str, Any] = {
    "edenai": {
        "models": {
            "claude-sonnet-4-6": {
                "reasoning": True,
                "limit": {"context": 200_000, "output": 64_000},
            },
            "deepseek-chat": {
                "reasoning": False,
                "limit": {"context": 131_072, "output": 131_072},
            },
            "custom": {
                "reasoning": False,
                "limit": {"context": 32_000, "output": 4_096},
            },
        }
    },
    "anthropic": {
        "models": {
            "claude-sonnet-4-6": {
                "reasoning": True,
                "reasoning_options": [
                    {
                        "type": "effort",
                        "values": ["auto", "low", "medium", "high", "max"],
                    },
                    {"type": "toggle"},
                ],
                "limit": {"context": 1_000_000, "output": 128_000},
            },
            "claude-sonnet-4-5": {
                "reasoning": True,
                "reasoning_options": [{"type": "toggle"}],
                "limit": {"context": 200_000, "output": 64_000},
            },
        }
    },
    "openai": {
        "models": {
            "gpt-5.4": {
                "reasoning": True,
                "reasoning_options": [
                    {
                        "type": "effort",
                        "values": ["none", "low", "medium", "high", "xhigh"],
                    }
                ],
                "limit": {
                    "context": 1_050_000,
                    "input": 922_000,
                    "output": 128_000,
                },
            },
            "gpt-5": {
                "reasoning": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["low", "medium", "high"]}
                ],
                "limit": {
                    "context": 400_000,
                    "input": 272_000,
                    "output": 128_000,
                },
            },
        }
    },
    "google": {
        "models": {
            "gemini-2.5-pro": {
                "reasoning": True,
                "limit": {"context": 1_048_576, "output": 65_536},
            },
            "gemini-3.1-pro-preview": {
                "reasoning": True,
                "limit": {"context": 1_048_576, "output": 65_536},
            },
        }
    },
    "deepseek": {
        "models": {
            "deepseek-reasoner": {
                "reasoning": True,
                "limit": {"context": 128_000, "output": 64_000},
            }
        }
    },
    "zhipuai": {
        "models": {
            "glm-5": {
                "reasoning": True,
                "reasoning_options": [{"type": "toggle"}],
                "limit": {"context": 200_000, "output": 16_384},
            }
        }
    },
}


@pytest.fixture(scope="session")
def seeded_xdg_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("xdg_cache")
    cache_file = root / "chrysa" / "models_dev.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(SAMPLE_MODELS_DEV), encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def _hermetic_models_dev_cache(
    seeded_xdg_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(seeded_xdg_cache))
    _reset_catalog_cache()
