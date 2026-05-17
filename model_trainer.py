import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    MODEL_FILE, VECTORIZER_FILE, LABEL_ENCODER_FILE,
    TRAINING_LOG_FILE
)
from nlp_processor import TextProcessor
from data_processing import DataProcessor


class ModelTrainer:
    def __init__(self):
        self.text_processor = TextProcessor()
        self.data_processor = DataProcessor()
        self.model = None
        self.label_encoder = LabelEncoder()
        self.training_history = self._load_training_history()
        self.is_trained = False
        self._load_model()

    def _load_training_history(self) -> List[Dict]:
        try:
            with open(TRAINING_LOG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return []

    def _save_training_history(self):
        with open(TRAINING_LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, ensure_ascii=False, indent=2)

    def _load_model(self):
        try:
            self.model = joblib.load(MODEL_FILE)
            self.text_processor.vectorizer = joblib.load(VECTORIZER_FILE)
            self.label_encoder = joblib.load(LABEL_ENCODER_FILE)
            self.is_trained = True
            print("模型加载成功")
        except FileNotFoundError:
            print("未找到预训练模型")

    def _save_model(self):
        joblib.dump(self.model, MODEL_FILE)
        joblib.dump(self.text_processor.vectorizer, VECTORIZER_FILE)
        joblib.dump(self.label_encoder, LABEL_ENCODER_FILE)
        print("模型保存成功")

    def get_available_models(self) -> Dict:
        return {
            'naive_bayes': ('朴素贝叶斯', MultinomialNB),
            'logistic_regression': ('逻辑回归', LogisticRegression),
            'random_forest': ('随机森林', RandomForestClassifier)
        }

    def train(self, model_type: str = 'naive_bayes', test_size: float = 0.2,
              max_features: int = 5000, model_params: Optional[Dict] = None) -> Dict:
        texts, labels = self.data_processor.get_training_data()

        if len(texts) < 10:
            return {'success': False, 'message': '训练样本不足，至少需要10条样本'}

        X = self.text_processor.fit_vectorizer(texts, max_features=max_features)
        X = self.text_processor.transform_texts(texts)
        y = self.label_encoder.fit_transform(labels)

        from collections import Counter
        label_counts = Counter(y)
        min_count = min(label_counts.values())
        
        if min_count >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

        models = self.get_available_models()
        if model_type not in models:
            return {'success': False, 'message': f'不支持的模型类型: {model_type}'}

        model_name, model_class = models[model_type]
        params = model_params or {}

        if model_type == 'logistic_regression':
            params.setdefault('max_iter', 1000)
            params.setdefault('class_weight', 'balanced')
        elif model_type == 'random_forest':
            params.setdefault('n_estimators', 100)
            params.setdefault('class_weight', 'balanced')

        self.model = model_class(**params)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        results = {
            'success': True,
            'model_name': model_name,
            'model_type': model_type,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'train_samples': X_train.shape[0],
            'test_samples': X_test.shape[0],
            'num_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist(),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        self.training_history.append(results)
        self._save_training_history()

        self._save_model()
        self.is_trained = True

        return results

    def incremental_train(self, new_texts: List[str], new_labels: List[str]) -> Dict:
        if not self.is_trained or self.model is None:
            return {'success': False, 'message': '请先进行初始训练'}

        existing_classes = set(self.label_encoder.classes_)
        new_classes = set(new_labels) - existing_classes

        if new_classes:
            all_classes = list(existing_classes | new_classes)
            self.label_encoder.fit(all_classes)

        X_new = self.text_processor.transform_texts(new_texts)
        y_new = self.label_encoder.transform(new_labels)

        if hasattr(self.model, 'partial_fit'):
            self.model.partial_fit(X_new, y_new, classes=np.unique(y_new))
        else:
            texts, labels = self.data_processor.get_training_data()
            all_texts = texts + new_texts
            all_labels = labels + new_labels
            X_all = self.text_processor.transform_texts(all_texts)
            y_all = self.label_encoder.transform(all_labels)
            self.model.fit(X_all, y_all)

        self._save_model()

        return {
            'success': True,
            'message': '增量训练完成',
            'new_samples': len(new_texts),
            'new_classes': list(new_classes)
        }

    def predict(self, text: str) -> Dict:
        if not self.is_trained or self.model is None:
            return {'success': False, 'message': '模型未训练'}

        X = self.text_processor.transform_texts([text])
        proba = self.model.predict_proba(X)[0]
        predicted_idx = np.argmax(proba)
        predicted_label = self.label_encoder.inverse_transform([predicted_idx])[0]

        top_indices = np.argsort(proba)[::-1][:5]
        top_predictions = []
        for idx in top_indices:
            if proba[idx] > 0.01:
                top_predictions.append({
                    'disease': self.label_encoder.inverse_transform([idx])[0],
                    'probability': float(proba[idx])
                })

        is_high_risk = self.text_processor.contains_high_risk(text)

        return {
            'success': True,
            'predicted_disease': predicted_label,
            'confidence': float(proba[predicted_idx]),
            'top_predictions': top_predictions,
            'is_high_risk': is_high_risk,
            'keywords': self.text_processor.extract_keywords(text)
        }

    def get_confusion_matrix(self) -> Optional[np.ndarray]:
        if not self.is_trained:
            return None

        texts, labels = self.data_processor.get_training_data()
        X = self.text_processor.transform_texts(texts)
        y_true = self.label_encoder.transform(labels)
        y_pred = self.model.predict(X)

        return confusion_matrix(y_true, y_pred)

    def get_classification_report(self) -> str:
        if not self.is_trained:
            return ''

        texts, labels = self.data_processor.get_training_data()
        X = self.text_processor.transform_texts(texts)
        y_true = self.label_encoder.transform(labels)
        y_pred = self.model.predict(X)

        return classification_report(
            y_true, y_pred,
            target_names=self.label_encoder.classes_,
            zero_division=0
        )

    def plot_training_history(self, save_path: Optional[str] = None):
        if len(self.training_history) == 0:
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        timestamps = [h['timestamp'] for h in self.training_history]
        accuracies = [h['accuracy'] for h in self.training_history]
        f1_scores = [h['f1_score'] for h in self.training_history]

        axes[0, 0].plot(range(len(accuracies)), accuracies, 'b-o')
        axes[0, 0].set_title('准确率变化')
        axes[0, 0].set_xlabel('训练轮次')
        axes[0, 0].set_ylabel('准确率')

        axes[0, 1].plot(range(len(f1_scores)), f1_scores, 'g-o')
        axes[0, 1].set_title('F1分数变化')
        axes[0, 1].set_xlabel('训练轮次')
        axes[0, 1].set_ylabel('F1分数')

        cm = self.get_confusion_matrix()
        if cm is not None:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
            axes[1, 0].set_title('混淆矩阵')
            axes[1, 0].set_xlabel('预测标签')
            axes[1, 0].set_ylabel('真实标签')

        axes[1, 1].axis('off')
        if self.training_history:
            latest = self.training_history[-1]
            info_text = f"最新训练结果\n\n"
            info_text += f"模型: {latest['model_name']}\n"
            info_text += f"准确率: {latest['accuracy']:.4f}\n"
            info_text += f"F1分数: {latest['f1_score']:.4f}\n"
            info_text += f"训练样本: {latest['train_samples']}\n"
            info_text += f"类别数: {latest['num_classes']}\n"
            info_text += f"训练时间: {latest['timestamp']}"
            axes[1, 1].text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig

    def get_training_stats(self) -> Dict:
        if len(self.training_history) == 0:
            return {'total_trainings': 0}

        latest = self.training_history[-1]
        return {
            'total_trainings': len(self.training_history),
            'latest_training': latest,
            'best_accuracy': max(h['accuracy'] for h in self.training_history),
            'avg_accuracy': np.mean([h['accuracy'] for h in self.training_history])
        }
