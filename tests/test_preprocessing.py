import ast
import re
import types
import unicodedata
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = ROOT / "src" / "preprocessing" / "text_cleaner.py"


def load_functions(*function_names):
    source = SOURCE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected_nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    module = ast.Module(body=selected_nodes, type_ignores=[])
    namespace = {
        "re": re,
        "unicodedata": unicodedata,
        "pd": types.SimpleNamespace(isna=lambda value: value is None),
    }
    exec(compile(module, str(SOURCE_FILE), "exec"), namespace)
    return [namespace[name] for name in function_names]


strip_accents, normalize_columns, clean_text = load_functions(
    "strip_accents", "normalize_columns", "clean_text"
)


class TestPreprocessing(unittest.TestCase):
    def test_normalize_columns_removes_accents_and_symbols(self):
        columns = [
            "Qu'est-ce que vous appréciez le plus à l'UV-BF ?",
            "Date publication",
        ]

        normalized = normalize_columns(columns)

        self.assertEqual(
            normalized,
            [
                "qu_est_ce_que_vous_appreciez_le_plus_a_l_uv_bf",
                "date_publication",
            ],
        )

    def test_clean_text_removes_urls_mentions_and_extra_spaces(self):
        text = "Bonjour @uvbf ! Voir https://uvbf.edu  #Info  Très bien  "

        cleaned = clean_text(text)

        self.assertEqual(cleaned, "bonjour voir très bien")

    def test_clean_text_returns_empty_string_for_missing_value(self):
        self.assertEqual(clean_text(None), "")


if __name__ == "__main__":
    unittest.main()
