import pandas as pd
import numpy as np
import re
import jieba
from typing import List, Dict, Tuple, Optional
from config import (
    DATASET_FILE, STOPWORDS_FILE, SYMPTOM_SYNONYMS,
    DEPARTMENTS, SEVERITY_LEVELS
)


class DataProcessor:
    def __init__(self):
        self.stopwords = self._load_stopwords()
        self.dataset = self._load_dataset()

    def _load_stopwords(self) -> set:
        try:
            with open(STOPWORDS_FILE, 'r', encoding='utf-8') as f:
                return set(line.strip() for line in f if line.strip())
        except FileNotFoundError:
            return set()

    def _load_dataset(self) -> pd.DataFrame:
        try:
            df = pd.read_csv(DATASET_FILE, encoding='utf-8')
            required_columns = [
                '症状描述', '年龄', '性别', '发病时长', '既往史',
                '对应疾病', '轻重等级', '推荐科室', '调理方案', '就医建议'
            ]
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                print(f"数据集缺少必要列: {missing}")
                return self._create_empty_dataset()
            return df
        except FileNotFoundError:
            return self._create_empty_dataset()

    def _create_empty_dataset(self) -> pd.DataFrame:
        columns = [
            '症状描述', '年龄', '性别', '发病时长', '诱发因素', '既往史',
            '对应疾病', '轻重等级', '推荐科室', '调理方案', '就医建议'
        ]
        return pd.DataFrame(columns=columns)

    def save_dataset(self):
        self.dataset.to_csv(DATASET_FILE, index=False, encoding='utf-8')

    def clean_text(self, text: str) -> str:
        if pd.isna(text) or not isinstance(text, str):
            return ''
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def synonym_normalization(self, text: str) -> str:
        for standard, synonyms in SYMPTOM_SYNONYMS.items():
            for syn in synonyms:
                text = text.replace(syn, standard)
        return text

    def add_sample(self, sample_data: Dict) -> bool:
        required_fields = ['症状描述', '对应疾病', '轻重等级', '推荐科室']
        for field in required_fields:
            if field not in sample_data or not sample_data[field]:
                print(f"缺少必填字段: {field}")
                return False

        sample_data['症状描述'] = self.clean_text(sample_data['症状描述'])
        sample_data['症状描述'] = self.synonym_normalization(sample_data['症状描述'])

        if sample_data['轻重等级'] not in SEVERITY_LEVELS:
            print(f"无效的轻重等级: {sample_data['轻重等级']}")
            return False

        if sample_data['推荐科室'] not in DEPARTMENTS:
            print(f"无效的推荐科室: {sample_data['推荐科室']}")
            return False

        new_row = pd.DataFrame([sample_data])
        self.dataset = pd.concat([self.dataset, new_row], ignore_index=True)
        self.save_dataset()
        return True

    def import_csv(self, file_path: str) -> Tuple[int, int]:
        try:
            new_data = pd.read_csv(file_path, encoding='utf-8')
            original_count = len(self.dataset)
            valid_samples = []

            for _, row in new_data.iterrows():
                sample = row.to_dict()
                if self._validate_sample(sample):
                    sample['症状描述'] = self.clean_text(sample.get('症状描述', ''))
                    sample['症状描述'] = self.synonym_normalization(sample['症状描述'])
                    valid_samples.append(sample)

            if valid_samples:
                valid_df = pd.DataFrame(valid_samples)
                self.dataset = pd.concat([self.dataset, valid_df], ignore_index=True)
                self.save_dataset()
                return len(valid_samples), len(new_data) - len(valid_samples)
            return 0, len(new_data)
        except Exception as e:
            print(f"导入失败: {str(e)}")
            return 0, 0

    def _validate_sample(self, sample: Dict) -> bool:
        required = ['症状描述', '对应疾病', '轻重等级', '推荐科室']
        for field in required:
            if field not in sample or pd.isna(sample[field]) or str(sample[field]).strip() == '':
                return False
        if sample['轻重等级'] not in SEVERITY_LEVELS:
            return False
        if sample['推荐科室'] not in DEPARTMENTS:
            return False
        return True

    def clean_dataset(self) -> Dict:
        stats = {
            'original_count': len(self.dataset),
            'duplicates_removed': 0,
            'invalid_removed': 0,
            'final_count': 0
        }

        duplicates = self.dataset.duplicated(subset=['症状描述', '对应疾病'], keep='first')
        stats['duplicates_removed'] = duplicates.sum()
        self.dataset = self.dataset[~duplicates]

        valid_mask = self.dataset.apply(self._validate_sample, axis=1)
        stats['invalid_removed'] = (~valid_mask).sum()
        self.dataset = self.dataset[valid_mask]

        self.dataset['症状描述'] = self.dataset['症状描述'].apply(self.clean_text)
        self.dataset['症状描述'] = self.dataset['症状描述'].apply(self.synonym_normalization)

        self.save_dataset()
        stats['final_count'] = len(self.dataset)
        return stats

    def get_dataset_stats(self) -> Dict:
        if len(self.dataset) == 0:
            return {'total_samples': 0}

        return {
            'total_samples': len(self.dataset),
            'by_department': self.dataset['推荐科室'].value_counts().to_dict(),
            'by_severity': self.dataset['轻重等级'].value_counts().to_dict(),
            'by_disease': self.dataset['对应疾病'].value_counts().head(10).to_dict()
        }

    def export_dataset(self, export_path: str):
        self.dataset.to_csv(export_path, index=False, encoding='utf-8')

    def get_training_data(self) -> Tuple[List[str], List[str]]:
        texts = self.dataset['症状描述'].fillna('').tolist()
        labels = self.dataset['对应疾病'].tolist()
        return texts, labels

    def get_all_diseases(self) -> List[str]:
        if len(self.dataset) == 0:
            return []
        return self.dataset['对应疾病'].unique().tolist()

    def get_disease_info(self, disease_name: str) -> Optional[Dict]:
        disease_data = self.dataset[self.dataset['对应疾病'] == disease_name]
        if len(disease_data) == 0:
            return None

        severity = disease_data['轻重等级'].mode().iloc[0] if len(disease_data['轻重等级'].mode()) > 0 else '轻症'
        department = disease_data['推荐科室'].mode().iloc[0] if len(disease_data['推荐科室'].mode()) > 0 else '内科'
        care_plan = disease_data['调理方案'].dropna().iloc[0] if len(disease_data['调理方案'].dropna()) > 0 else ''
        medical_advice = disease_data['就医建议'].dropna().iloc[0] if len(disease_data['就医建议'].dropna()) > 0 else ''

        return {
            'disease': disease_name,
            'severity': severity,
            'department': department,
            'care_plan': care_plan,
            'medical_advice': medical_advice
        }
