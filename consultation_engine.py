import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from config import HISTORY_DIR, DISCLAIMER, EMERGENCY_REMINDER, HIGH_RISK_SYMPTOMS
from model_trainer import ModelTrainer
from data_processing import DataProcessor


class ConsultationEngine:
    def __init__(self):
        self.model_trainer = ModelTrainer()
        self.data_processor = DataProcessor()
        self.current_session = {}
        self.conversation_history = []
        self.question_index = 0
        self._init_questions()

    def _init_questions(self):
        self.questions = [
            {
                'id': 'age',
                'question': '请问您的年龄是多少？',
                'type': 'number',
                'required': True
            },
            {
                'id': 'gender',
                'question': '请问您的性别是？',
                'type': 'choice',
                'options': ['男', '女', '其他'],
                'required': True
            },
            {
                'id': 'past_history',
                'question': '是否有既往病史？（如：高血压、糖尿病、心脏病等，如无请填"无"）',
                'type': 'text',
                'required': False
            },
            {
                'id': 'symptoms',
                'question': '请详细描述您目前的主要症状：（如：头痛、发烧、咳嗽等）',
                'type': 'text',
                'required': True
            },
            {
                'id': 'duration',
                'question': '这些症状持续多长时间了？',
                'type': 'text',
                'required': True
            },
            {
                'id': 'severity',
                'question': '症状的严重程度如何？',
                'type': 'choice',
                'options': ['轻微', '中等', '严重', '非常严重'],
                'required': True
            },
            {
                'id': 'accompanying',
                'question': '是否有其他伴随症状？（如无请填"无"）',
                'type': 'text',
                'required': False
            }
        ]

    def start_new_session(self) -> Dict:
        self.current_session = {
            'session_id': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'start_time': datetime.now().isoformat(),
            'answers': {},
            'symptoms_text': '',
            'prediction': None,
            'result': None
        }
        self.question_index = 0
        self.conversation_history = []
        return {
            'session_id': self.current_session['session_id'],
            'question': self.questions[0]['question'],
            'question_type': self.questions[0]['type'],
            'options': self.questions[0].get('options'),
            'progress': f'{self.question_index + 1}/{len(self.questions)}'
        }

    def answer_question(self, answer: str) -> Dict:
        if not self.current_session:
            return {'error': '请先开始新的问诊'}

        current_q = self.questions[self.question_index]
        self.current_session['answers'][current_q['id']] = answer
        self.conversation_history.append({
            'question': current_q['question'],
            'answer': answer
        })

        if current_q['id'] in ['symptoms', 'accompanying'] and answer and answer != '无':
            self.current_session['symptoms_text'] += ' ' + answer

        self.question_index += 1

        if self.question_index >= len(self.questions):
            return self._generate_result()

        next_q = self.questions[self.question_index]
        return {
            'question': next_q['question'],
            'question_type': next_q['type'],
            'options': next_q.get('options'),
            'progress': f'{self.question_index + 1}/{len(self.questions)}',
            'completed': False
        }

    def _generate_result(self) -> Dict:
        symptoms_text = self.current_session['symptoms_text'].strip()

        is_high_risk = self._check_high_risk_symptoms(symptoms_text)

        if self.model_trainer.is_trained and symptoms_text:
            prediction = self.model_trainer.predict(symptoms_text)
        else:
            prediction = {
                'success': False,
                'predicted_disease': '未知',
                'confidence': 0,
                'top_predictions': [],
                'is_high_risk': is_high_risk,
                'keywords': []
            }

        self.current_session['prediction'] = prediction

        result = self._build_result(prediction, is_high_risk)
        self.current_session['result'] = result
        self.current_session['end_time'] = datetime.now().isoformat()

        self._save_session()

        return {
            'completed': True,
            'result': result,
            'disclaimer': DISCLAIMER
        }

    def _check_high_risk_symptoms(self, text: str) -> bool:
        text_lower = text.lower()
        for symptom in HIGH_RISK_SYMPTOMS:
            if symptom in text_lower:
                return True
        return False

    def _build_result(self, prediction: Dict, is_high_risk: bool) -> Dict:
        predicted_disease = prediction.get('predicted_disease', '未知')
        disease_info = self.data_processor.get_disease_info(predicted_disease)

        severity = '轻症'
        if disease_info:
            severity = disease_info.get('severity', '轻症')

        if is_high_risk:
            severity = '急症'

        result = {
            'predicted_disease': predicted_disease,
            'confidence': prediction.get('confidence', 0),
            'top_predictions': prediction.get('top_predictions', []),
            'severity': severity,
            'is_high_risk': is_high_risk,
            'extracted_keywords': prediction.get('keywords', []),
            'department': '内科',
            'care_plan': '',
            'medical_advice': '',
            'emergency_alert': EMERGENCY_REMINDER if is_high_risk else ''
        }

        if disease_info:
            result['department'] = disease_info.get('department', '内科')
            result['care_plan'] = disease_info.get('care_plan', '')
            result['medical_advice'] = disease_info.get('medical_advice', '')

        if severity == '轻症' and not result['care_plan']:
            result['care_plan'] = '1. 注意休息，保持充足睡眠\n2. 多饮温水，饮食清淡\n3. 密切观察症状变化\n4. 如症状加重请及时就医'

        if severity == '中症' and not result['medical_advice']:
            result['medical_advice'] = '建议前往医院相关科室进行检查和治疗'

        return result

    def _save_session(self):
        session_file = os.path.join(
            HISTORY_DIR,
            f"consultation_{self.current_session['session_id']}.json"
        )
        with open(session_file, 'w', encoding='utf-8') as f:
            json.dump(self.current_session, f, ensure_ascii=False, indent=2)

    def get_history_sessions(self) -> List[Dict]:
        sessions = []
        for filename in os.listdir(HISTORY_DIR):
            if filename.startswith('consultation_') and filename.endswith('.json'):
                filepath = os.path.join(HISTORY_DIR, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    sessions.append(json.load(f))
        sessions.sort(key=lambda x: x['start_time'], reverse=True)
        return sessions

    def get_session_detail(self, session_id: str) -> Optional[Dict]:
        session_file = os.path.join(HISTORY_DIR, f"consultation_{session_id}.json")
        if os.path.exists(session_file):
            with open(session_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def quick_consultation(self, symptoms_text: str) -> Dict:
        is_high_risk = self._check_high_risk_symptoms(symptoms_text)

        if self.model_trainer.is_trained:
            prediction = self.model_trainer.predict(symptoms_text)
        else:
            prediction = {
                'success': False,
                'predicted_disease': '未知',
                'confidence': 0,
                'top_predictions': [],
                'is_high_risk': is_high_risk,
                'keywords': []
            }

        result = self._build_result(prediction, is_high_risk)

        return {
            'result': result,
            'disclaimer': DISCLAIMER
        }

    def get_disease_info_by_name(self, disease_name: str) -> Optional[Dict]:
        return self.data_processor.get_disease_info(disease_name)

    def get_all_known_diseases(self) -> List[str]:
        return self.data_processor.get_all_diseases()

    def get_statistics(self) -> Dict:
        diseases = self.get_all_known_diseases()
        training_stats = self.model_trainer.get_training_stats()
        history_count = len(self.get_history_sessions())

        return {
            'known_diseases_count': len(diseases),
            'known_diseases': diseases[:20],
            'total_consultations': history_count,
            'model_trained': self.model_trainer.is_trained,
            'training_stats': training_stats
        }
