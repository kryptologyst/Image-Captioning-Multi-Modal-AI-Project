"""Evaluation metrics for image captioning."""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from sacrebleu import BLEU
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.bleu.bleu import Bleu

logger = logging.getLogger(__name__)


class CaptioningMetrics:
    """Collection of captioning evaluation metrics."""

    def __init__(self, metrics: Optional[List[str]] = None) -> None:
        """Initialize metrics.
        
        Args:
            metrics: List of metrics to compute. If None, uses all available metrics.
        """
        self.metrics = metrics or [
            "bleu", "meteor", "rouge", "cider", "bert_score"
        ]
        
        # Initialize metric calculators
        self._init_metrics()

    def _init_metrics(self) -> None:
        """Initialize metric calculators."""
        if "bleu" in self.metrics:
            try:
                self.bleu_calculator = BLEU()
            except Exception as e:
                logger.warning(f"Failed to initialize BLEU: {e}")
                self.metrics.remove("bleu")
        
        if "meteor" in self.metrics:
            try:
                self.meteor_calculator = Meteor()
            except Exception as e:
                logger.warning(f"Failed to initialize METEOR: {e}")
                self.metrics.remove("meteor")
        
        if "rouge" in self.metrics:
            try:
                self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            except Exception as e:
                logger.warning(f"Failed to initialize ROUGE: {e}")
                self.metrics.remove("rouge")
        
        if "cider" in self.metrics:
            try:
                self.cider_calculator = Cider()
            except Exception as e:
                logger.warning(f"Failed to initialize CIDEr: {e}")
                self.metrics.remove("cider")
        
        if "bert_score" in self.metrics:
            # BERTScore doesn't need initialization
            pass

    def compute_bleu(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """Compute BLEU scores.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing BLEU scores.
        """
        try:
            # Convert references to the format expected by sacrebleu
            refs = [[ref] for ref in references]
            
            # Compute BLEU score
            bleu_score = self.bleu_calculator.corpus_score(predictions, refs)
            
            return {
                "bleu": bleu_score.score,
                "bleu_1": bleu_score.precisions[0],
                "bleu_2": bleu_score.precisions[1],
                "bleu_3": bleu_score.precisions[2],
                "bleu_4": bleu_score.precisions[3],
            }
        except Exception as e:
            logger.error(f"Error computing BLEU: {e}")
            return {"bleu": 0.0, "bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0}

    def compute_meteor(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """Compute METEOR scores.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing METEOR scores.
        """
        try:
            # Prepare data for METEOR
            gts = {i: refs for i, refs in enumerate(references)}
            res = {i: [pred] for i, pred in enumerate(predictions)}
            
            # Compute METEOR score
            meteor_score, _ = self.meteor_calculator.compute_score(gts, res)
            
            return {"meteor": meteor_score}
        except Exception as e:
            logger.error(f"Error computing METEOR: {e}")
            return {"meteor": 0.0}

    def compute_rouge(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """Compute ROUGE scores.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing ROUGE scores.
        """
        try:
            rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
            
            for pred, refs in zip(predictions, references):
                # Use the first reference for ROUGE computation
                ref = refs[0] if refs else ""
                scores = self.rouge_scorer.score(ref, pred)
                
                rouge_scores["rouge1"].append(scores["rouge1"].fmeasure)
                rouge_scores["rouge2"].append(scores["rouge2"].fmeasure)
                rouge_scores["rougeL"].append(scores["rougeL"].fmeasure)
            
            return {
                "rouge1": np.mean(rouge_scores["rouge1"]),
                "rouge2": np.mean(rouge_scores["rouge2"]),
                "rougeL": np.mean(rouge_scores["rougeL"]),
            }
        except Exception as e:
            logger.error(f"Error computing ROUGE: {e}")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    def compute_cider(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """Compute CIDEr scores.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing CIDEr scores.
        """
        try:
            # Prepare data for CIDEr
            gts = {i: refs for i, refs in enumerate(references)}
            res = {i: [pred] for i, pred in enumerate(predictions)}
            
            # Compute CIDEr score
            cider_score, _ = self.cider_calculator.compute_score(gts, res)
            
            return {"cider": cider_score}
        except Exception as e:
            logger.error(f"Error computing CIDEr: {e}")
            return {"cider": 0.0}

    def compute_bert_score(self, predictions: List[str], references: List[List[str]]) -> Dict[str, float]:
        """Compute BERTScore.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing BERTScore.
        """
        try:
            # Flatten references for BERTScore
            refs_flat = [refs[0] if refs else "" for refs in references]
            
            # Compute BERTScore
            P, R, F1 = bert_score(predictions, refs_flat, lang="en", verbose=False)
            
            return {
                "bert_score_precision": P.mean().item(),
                "bert_score_recall": R.mean().item(),
                "bert_score_f1": F1.mean().item(),
            }
        except Exception as e:
            logger.error(f"Error computing BERTScore: {e}")
            return {"bert_score_precision": 0.0, "bert_score_recall": 0.0, "bert_score_f1": 0.0}

    def compute_all_metrics(
        self, 
        predictions: List[str], 
        references: List[List[str]]
    ) -> Dict[str, float]:
        """Compute all enabled metrics.
        
        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.
            
        Returns:
            Dictionary containing all computed metrics.
        """
        results = {}
        
        if "bleu" in self.metrics:
            results.update(self.compute_bleu(predictions, references))
        
        if "meteor" in self.metrics:
            results.update(self.compute_meteor(predictions, references))
        
        if "rouge" in self.metrics:
            results.update(self.compute_rouge(predictions, references))
        
        if "cider" in self.metrics:
            results.update(self.compute_cider(predictions, references))
        
        if "bert_score" in self.metrics:
            results.update(self.compute_bert_score(predictions, references))
        
        return results


class CaptioningEvaluator:
    """Evaluator for image captioning models."""

    def __init__(self, metrics: Optional[List[str]] = None) -> None:
        """Initialize evaluator.
        
        Args:
            metrics: List of metrics to compute.
        """
        self.metrics_calculator = CaptioningMetrics(metrics)

    def evaluate_model(
        self,
        model: Any,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
    ) -> Dict[str, float]:
        """Evaluate model on a dataset.
        
        Args:
            model: Captioning model to evaluate.
            dataloader: Data loader for evaluation.
            device: Device to run evaluation on.
            
        Returns:
            Dictionary containing evaluation metrics.
        """
        predictions = []
        references = []
        
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                images = batch["images"].to(device)
                captions = batch["captions"]
                
                # Generate predictions
                batch_predictions = []
                for i in range(len(images)):
                    pred = model.generate_caption(images[i])
                    batch_predictions.append(pred)
                
                predictions.extend(batch_predictions)
                references.extend([[cap] for cap in captions])
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_all_metrics(predictions, references)
        
        return metrics

    def create_leaderboard(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None,
    ) -> str:
        """Create a leaderboard from evaluation results.
        
        Args:
            results: Dictionary mapping model names to their metrics.
            save_path: Path to save leaderboard (optional).
            
        Returns:
            Formatted leaderboard string.
        """
        if not results:
            return "No results to display."
        
        # Get all metric names
        all_metrics = set()
        for model_results in results.values():
            all_metrics.update(model_results.keys())
        
        all_metrics = sorted(all_metrics)
        
        # Create table header
        header = "Model".ljust(20)
        for metric in all_metrics:
            header += metric.ljust(12)
        
        # Create table rows
        rows = [header, "=" * len(header)]
        
        for model_name, metrics in results.items():
            row = model_name.ljust(20)
            for metric in all_metrics:
                value = metrics.get(metric, 0.0)
                row += f"{value:.4f}".ljust(12)
            rows.append(row)
        
        leaderboard = "\n".join(rows)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(leaderboard)
        
        return leaderboard
