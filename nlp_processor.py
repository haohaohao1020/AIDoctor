import jieba
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Set
import numpy as np
from config import STOPWORDS_FILE, SYMPTOM_SYNONYMS


class TextProcessor:
    def __init__(self):
        self.stopwords = self._load_stopwords()
        self.vectorizer = None
        self._init_jieba()

    def _load_stopwords(self) -> Set[str]:
        try:
            with open(STOPWORDS_FILE, 'r', encoding='utf-8') as f:
                return set(line.strip() for line in f if line.strip())
        except FileNotFoundError:
            return set()

    def _init_jieba(self):
        medical_words = [
            '发烧', '咳嗽', '头痛', '头晕', '恶心', '呕吐', '腹泻', '腹痛',
            '胸痛', '呼吸困难', '皮疹', '瘙痒', '关节痛', '腰痛', '失眠',
            '心悸', '胸闷', '乏力', '水肿', '尿频', '尿急', '尿痛'
        ]
        for word in medical_words:
            jieba.add_word(word)

    def clean_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ''
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def synonym_normalize(self, text: str) -> str:
        for standard, synonyms in SYMPTOM_SYNONYMS.items():
            for syn in synonyms:
                text = text.replace(syn, standard)
        return text

    def tokenize(self, text: str) -> List[str]:
        text = self.clean_text(text)
        text = self.synonym_normalize(text)
        words = jieba.lcut(text)
        words = [w for w in words if w not in self.stopwords and len(w) > 1]
        return words

    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        words = self.tokenize(text)
        if not words:
            return []
        
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:top_k]]

    def fit_vectorizer(self, texts: List[str], max_features: int = 5000):
        tokenized_texts = [' '.join(self.tokenize(text)) for text in texts]
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2
        )
        self.vectorizer.fit(tokenized_texts)
        return self.vectorizer

    def transform_texts(self, texts: List[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_vectorizer first.")
        tokenized_texts = [' '.join(self.tokenize(text)) for text in texts]
        return self.vectorizer.transform(tokenized_texts)

    def get_feature_names(self) -> List[str]:
        if self.vectorizer is None:
            return []
        return self.vectorizer.get_feature_names_out().tolist()

    def symptom_similarity(self, text1: str, text2: str) -> float:
        keywords1 = set(self.extract_keywords(text1, top_k=20))
        keywords2 = set(self.extract_keywords(text2, top_k=20))
        if not keywords1 or not keywords2:
            return 0.0
        intersection = len(keywords1 & keywords2)
        union = len(keywords1 | keywords2)
        return intersection / union if union > 0 else 0.0

    def contains_high_risk(self, text: str) -> bool:
        from config import HIGH_RISK_SYMPTOMS
        text_lower = text.lower()
        for symptom in HIGH_RISK_SYMPTOMS:
            if symptom in text_lower:
                return True
        return False

    def combine_symptoms(self, symptoms_list: List[str]) -> str:
        all_text = ' '.join(symptoms_list)
        return self.clean_text(all_text)

    def get_symptom_vector(self, text: str) -> np.ndarray:
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted")
        tokenized = ' '.join(self.tokenize(text))
        return self.vectorizer.transform([tokenized]).toarray()[0]
