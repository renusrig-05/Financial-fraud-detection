"""Evaluation metrics and visualization for fraud detection models."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score, precision_score,
    recall_score, accuracy_score, auc
)


class ModelEvaluator:
    """Evaluate fraud detection model performance."""
    
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = None
        self.y_pred_proba = None
    
    def evaluate(self, threshold=0.5):
        """Generate comprehensive evaluation report."""
        self.y_pred_proba = self.model.predict_proba(self.X_test)
        self.y_pred = (self.y_pred_proba >= threshold).astype(int)
        
        report = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision': precision_score(self.y_test, self.y_pred, zero_division=0),
            'recall': recall_score(self.y_test, self.y_pred, zero_division=0),
            'f1': f1_score(self.y_test, self.y_pred, zero_division=0),
            'roc_auc': roc_auc_score(self.y_test, self.y_pred_proba),
        }
        
        return report
    
    def print_report(self, threshold=0.5):
        """Print detailed classification report."""
        self.y_pred_proba = self.model.predict_proba(self.X_test)
        self.y_pred = (self.y_pred_proba >= threshold).astype(int)
        
        print("\n" + "="*60)
        print("FRAUD DETECTION MODEL EVALUATION")
        print("="*60)
        
        report = self.evaluate(threshold)
        for metric, value in report.items():
            print(f"{metric.upper():15s}: {value:.4f}")
        
        print("\nCLASSIFICATION REPORT:")
        print(classification_report(self.y_test, self.y_pred, 
                                   target_names=['No Fraud', 'Fraud']))
        
        cm = confusion_matrix(self.y_test, self.y_pred)
        print("\nCONFUSION MATRIX:")
        print(f"True Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
        print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")
    
    def plot_roc_curve(self, figsize=(10, 6)):
        """Plot ROC curve."""
        fpr, tpr, _ = roc_curve(self.y_test, self.y_pred_proba)
        auc_score = auc(fpr, tpr)
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Fraud Detection')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        return plt
    
    def plot_precision_recall(self, figsize=(10, 6)):
        """Plot precision-recall curve."""
        precision, recall, _ = precision_recall_curve(self.y_test, self.y_pred_proba)
        avg_precision = auc(recall, precision)
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Fraud Detection')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        return plt
    
    def plot_confusion_matrix(self, threshold=0.5, figsize=(8, 6)):
        """Plot confusion matrix heatmap."""
        self.y_pred_proba = self.model.predict_proba(self.X_test)
        self.y_pred = (self.y_pred_proba >= threshold).astype(int)
        
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Fraud', 'Fraud'],
                   yticklabels=['No Fraud', 'Fraud'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix - Fraud Detection')
        return plt
    
    def plot_threshold_analysis(self, figsize=(12, 5)):
        """Analyze metrics across different thresholds."""
        thresholds = np.arange(0.1, 0.95, 0.05)
        metrics = {'precision': [], 'recall': [], 'f1': []}
        
        for threshold in thresholds:
            y_pred = (self.y_pred_proba >= threshold).astype(int)
            metrics['precision'].append(precision_score(self.y_test, y_pred, zero_division=0))
            metrics['recall'].append(recall_score(self.y_test, y_pred, zero_division=0))
            metrics['f1'].append(f1_score(self.y_test, y_pred, zero_division=0))
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Metrics vs threshold
        axes[0].plot(thresholds, metrics['precision'], label='Precision', marker='o')
        axes[0].plot(thresholds, metrics['recall'], label='Recall', marker='s')
        axes[0].plot(thresholds, metrics['f1'], label='F1-Score', marker='^')
        axes[0].set_xlabel('Decision Threshold')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Metrics vs Decision Threshold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Precision vs Recall trade-off
        axes[1].plot(metrics['recall'], metrics['precision'], marker='o', linewidth=2)
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision-Recall Trade-off')
        axes[1].grid(alpha=0.3)
        
        return plt


def compare_models(models_dict, X_test, y_test):
    """Compare multiple models."""
    results = []
    
    for model_name, model in models_dict.items():
        evaluator = ModelEvaluator(model, X_test, y_test)
        report = evaluator.evaluate()
        report['model'] = model_name
        results.append(report)
    
    results_df = pd.DataFrame(results)
    return results_df.set_index('model')
