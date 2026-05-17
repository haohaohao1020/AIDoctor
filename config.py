import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
LOG_DIR = os.path.join(BASE_DIR, 'logs')
HISTORY_DIR = os.path.join(BASE_DIR, 'history')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

DATASET_FILE = os.path.join(DATA_DIR, 'medical_dataset.csv')
STOPWORDS_FILE = os.path.join(DATA_DIR, 'stopwords.txt')
MODEL_FILE = os.path.join(MODEL_DIR, 'medical_classifier.pkl')
VECTORIZER_FILE = os.path.join(MODEL_DIR, 'vectorizer.pkl')
LABEL_ENCODER_FILE = os.path.join(MODEL_DIR, 'label_encoder.pkl')
TRAINING_LOG_FILE = os.path.join(LOG_DIR, 'training_history.json')

DEPARTMENTS = [
    '内科', '外科', '儿科', '皮肤科', '呼吸科', 
    '消化科', '神经内科', '骨科', '急诊科'
]

SEVERITY_LEVELS = ['轻症', '中症', '重症', '急症']

HIGH_RISK_SYMPTOMS = [
    '胸痛', '胸闷', '呼吸困难', '窒息', '剧烈腹痛', 
    '高烧', '惊厥', '抽搐', '昏迷', '意识模糊',
    '大量出血', '呕血', '咯血', '中风', '心梗'
]

SYMPTOM_SYNONYMS = {
    '发烧': ['发热', '高烧', '低烧', '体温高'],
    '头疼': ['头痛', '脑袋疼', '头胀'],
    '咳嗽': ['干咳', '咳痰', '咳嗽不止'],
    '拉肚子': ['腹泻', '拉稀', '闹肚子'],
    '肚子疼': ['腹痛', '肚子痛', '小腹疼'],
    '感冒': ['伤风', '受凉', '着凉'],
    '胃疼': ['胃痛', '胃不舒服', '胃部不适'],
    '失眠': ['睡不着', '睡不好', '睡眠差'],
    '头晕': ['头昏', '眩晕', '昏沉'],
    '恶心': ['想吐', '反胃', '恶心想吐']
}

RESTRICTED_WORDS = [
    '处方', '开药', '剂量', '服用', '注射', '输液',
    '确诊', '诊断', '治愈', '根治', '治疗'
]

DISCLAIMER = """
⚠️ **重要声明**：本系统仅提供医疗科普参考，不能替代执业医师的专业诊断。
如有不适，请及时前往正规医院就诊。
"""

EMERGENCY_REMINDER = """
🚨 **紧急就医提醒**：您的症状可能存在高风险，请立即前往医院急诊科就诊！
"""
