import os
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestProjectStructure(unittest.TestCase):
    def test_preprocessing_outputs_to_data_processed(self):
        content = (ROOT / "src" / "preprocessing" / "text_cleaner.py").read_text(encoding="utf-8")
        self.assertIn('"data", "processed", "preprocessed_dataset.csv"', content)

    def test_training_reads_from_processed_and_writes_to_models(self):
        content = (ROOT / "src" / "training" / "train_models.py").read_text(encoding="utf-8")
        self.assertIn('"data", "processed", "annotated_sentiment_data.csv"', content)
        self.assertIn('"best_pipeline.pkl"', content)

    def test_vectorisation_outputs_are_outside_src(self):
        content = (ROOT / "src" / "vectorisation" / "vectorisation.py").read_text(encoding="utf-8")
        self.assertIn('"data", "processed", "tfidf_matrix.npz"', content)
        self.assertIn('"models", "tfidf_vectorizer.pkl"', content)


if __name__ == "__main__":
    unittest.main()
