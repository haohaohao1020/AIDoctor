import streamlit as st
import pandas as pd
import json
import os
from io import StringIO

st.set_page_config(
    page_title="智能医生问诊系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

from config import (
    DEPARTMENTS, SEVERITY_LEVELS, DISCLAIMER,
    DATASET_FILE
)
from data_processing import DataProcessor
from model_trainer import ModelTrainer
from consultation_engine import ConsultationEngine


@st.cache_resource
def get_data_processor():
    return DataProcessor()


@st.cache_resource
def get_model_trainer():
    return ModelTrainer()


@st.cache_resource
def get_consultation_engine():
    return ConsultationEngine()


def main():
    st.title("🏥 智能医生问诊系统")
    st.markdown("---")

    if 'consultation_state' not in st.session_state:
        st.session_state.consultation_state = {
            'active': False,
            'engine': None,
            'current_question': None,
            'result': None
        }

    page = st.sidebar.selectbox(
        "选择功能",
        ["智能问诊", "快速咨询", "数据集管理", "模型训练", "问诊历史", "系统概览"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(DISCLAIMER)

    if page == "智能问诊":
        consultation_page()
    elif page == "快速咨询":
        quick_consult_page()
    elif page == "数据集管理":
        dataset_page()
    elif page == "模型训练":
        training_page()
    elif page == "问诊历史":
        history_page()
    elif page == "系统概览":
        overview_page()


def consultation_page():
    st.header("🩺 智能问诊")

    engine = get_consultation_engine()

    if st.button("开始新问诊", type="primary"):
        result = engine.start_new_session()
        st.session_state.consultation_state['active'] = True
        st.session_state.consultation_state['current_question'] = result
        st.session_state.consultation_state['result'] = None
        st.rerun()

    if st.session_state.consultation_state['active']:
        q_data = st.session_state.consultation_state['current_question']

        if q_data:
            st.info(f"进度: {q_data.get('progress', '')}")
            st.subheader(f"问题：{q_data['question']}")

            answer = ""
            if q_data['question_type'] == 'number':
                answer = st.number_input("请输入", min_value=0, max_value=120, value=25)
                answer = str(answer)
            elif q_data['question_type'] == 'choice':
                answer = st.selectbox("请选择", q_data.get('options', []))
            else:
                answer = st.text_area("请输入", height=100)

            if st.button("下一步", type="primary"):
                if answer:
                    result = engine.answer_question(str(answer))

                    if result.get('completed'):
                        st.session_state.consultation_state['result'] = result
                        st.session_state.consultation_state['active'] = False
                        st.rerun()
                    else:
                        st.session_state.consultation_state['current_question'] = result
                        st.rerun()
                else:
                    st.warning("请填写答案")

    if st.session_state.consultation_state.get('result'):
        result = st.session_state.consultation_state['result']
        display_consultation_result(result)


def quick_consult_page():
    st.header("⚡ 快速咨询")

    st.info("直接输入您的症状，AI将快速为您分析")

    symptoms = st.text_area("请描述您的症状", height=150,
                         placeholder="例如：头痛、发烧、咳嗽、喉咙痛...")

    if st.button("开始分析", type="primary"):
        if symptoms:
            engine = get_consultation_engine()
            result = engine.quick_consultation(symptoms)
            display_consultation_result(result)
        else:
            st.warning("请输入您的症状")


def display_consultation_result(result):
    st.markdown("---")
    st.subheader("📋 问诊结果")

    result_data = result.get('result', {})

    if result_data.get('is_high_risk'):
        st.error(result_data.get('emergency_alert', ''))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 诊断信息")
        disease = result_data.get('predicted_disease', '未知')
        confidence = result_data.get('confidence', 0)
        st.metric("可能病症", disease)
        st.metric("置信度", f"{confidence * 100:.1f}%")

        severity = result_data.get('severity', '轻症')
        if severity == '轻症':
            severity_color = '🟢'
        elif severity == '中症':
            severity_color = '🟡'
        else:
            severity_color = '🔴'
        st.write(f"严重程度: {severity_color} {severity}")

        st.write(f"建议科室: 🏥 {result_data.get('department', '内科')}")

        top_preds = result_data.get('top_predictions', [])
        if top_preds:
            st.markdown("#### 其他可能")
            for pred in top_preds[1:4]:
                if pred['probability'] > 0.05:
                    st.write(f"- {pred['disease']}: {pred['probability'] * 100:.1f}%")

    with col2:
        keywords = result_data.get('extracted_keywords', [])
        if keywords:
            st.markdown("### 提取的关键词")
            st.write(", ".join(keywords))

        care_plan = result_data.get('care_plan', '')
        if care_plan:
            st.markdown("### 🏠 居家护理建议")
            st.write(care_plan)

        medical_advice = result_data.get('medical_advice', '')
        if medical_advice:
            st.markdown("### 👨‍⚕️ 就医建议")
            st.info(medical_advice)

    st.markdown("---")
    st.warning(DISCLAIMER)


def dataset_page():
    st.header("📊 数据集管理")

    dp = get_data_processor()

    tab1, tab2, tab3, tab4 = st.tabs(["数据集概览", "添加样本", "导入数据", "数据清洗"])

    with tab1:
        stats = dp.get_dataset_stats()
        st.subheader("数据统计")

        col1, col2, col3 = st.columns(3)
        col1.metric("总样本数", stats.get('total_samples', 0))

        by_dept = stats.get('by_department', {})
        if by_dept:
            col2.metric("覆盖科室数", len(by_dept))

        by_severity = stats.get('by_severity', {})
        if by_severity:
            col3.metric("严重等级数", len(by_severity))

        if len(dp.dataset) > 0:
            st.subheader("数据集预览")
            st.dataframe(dp.dataset, use_container_width=True)

    with tab2:
        st.subheader("添加新样本")

        with st.form("add_sample_form"):
            symptoms = st.text_area("症状描述 *")
            col1, col2 = st.columns(2)
            with col1:
                disease = st.text_input("对应疾病 *")
                severity = st.selectbox("轻重等级 *", SEVERITY_LEVELS)
            with col2:
                department = st.selectbox("推荐科室 *", DEPARTMENTS)
                duration = st.text_input("发病时长")

            care_plan = st.text_area("调理方案")
            medical_advice = st.text_area("就医建议")

            if st.form_submit_button("添加样本", type="primary"):
                if symptoms and disease:
                    sample = {
                        '症状描述': symptoms,
                        '对应疾病': disease,
                        '轻重等级': severity,
                        '推荐科室': department,
                        '发病时长': duration,
                        '调理方案': care_plan,
                        '就医建议': medical_advice,
                        '年龄': '',
                        '性别': '',
                        '既往史': ''
                    }
                    success = dp.add_sample(sample)
                    if success:
                        st.success("样本添加成功！")
                        st.rerun()
                    else:
                        st.error("添加失败")
                else:
                    st.warning("请填写必填项")

    with tab3:
        st.subheader("导入CSV数据")
        uploaded_file = st.file_uploader("选择CSV文件", type="csv")
        if uploaded_file is not None:
            try:
                bytes_data = uploaded_file.getvalue()
                stringio = StringIO(bytes_data.decode("utf-8"))
                temp_path = "temp_import.csv"
                with open(temp_path, "w", encoding="utf-8") as f:
                    f.write(stringio.getvalue())

                success_count, failed_count = dp.import_csv(temp_path)
                os.remove(temp_path)

                st.success(f"成功导入 {success_count} 条样本，跳过 {failed_count} 条无效样本")
                st.rerun()
            except Exception as e:
                st.error(f"导入失败: {str(e)}")

        st.download_button(
            "导出当前数据集",
            dp.dataset.to_csv(index=False, encoding='utf-8'),
            "medical_dataset.csv",
            "text/csv"
        )

    with tab4:
        st.subheader("数据清洗")
        if st.button("执行数据清洗", type="primary"):
            stats = dp.clean_dataset()
            st.success(f"""
            清洗完成！
            - 原始样本数: {stats['original_count']}
            - 移除重复: {stats['duplicates_removed']}
            - 移除无效: {stats['invalid_removed']}
            - 最终样本数: {stats['final_count']}
            """)
            st.rerun()


def training_page():
    st.header("🤖 模型训练")

    trainer = get_model_trainer()

    tab1, tab2, tab3 = st.tabs(["训练模型", "训练历史", "模型评估"])

    with tab1:
        st.subheader("模型训练设置")

        col1, col2 = st.columns(2)

        with col1:
            model_type = st.selectbox(
                "选择模型",
                ["naive_bayes", "logistic_regression", "random_forest"],
                format_func=lambda x: {
                    "naive_bayes": "朴素贝叶斯",
                    "logistic_regression": "逻辑回归",
                    "random_forest": "随机森林"
                }[x]
            )
            test_size = st.slider("测试集比例", 0.1, 0.4, 0.2)
            max_features = st.slider("最大特征数", 1000, 10000, 5000)

        with col2:
            stats = trainer.data_processor.get_dataset_stats()
            st.info(f"当前样本数: {stats.get('total_samples', 0)}")
            st.info(f"模型状态: {'已训练' if trainer.is_trained else '未训练'}")

        if st.button("开始训练", type="primary"):
            with st.spinner("训练中..."):
                result = trainer.train(
                    model_type=model_type,
                    test_size=test_size,
                    max_features=max_features
                )

                if result['success']:
                    st.success("训练完成！")
                    st.json(result)
                    st.rerun()
                else:
                    st.error(result.get('message', '训练失败'))

    with tab2:
        st.subheader("训练历史")
        training_stats = trainer.get_training_stats()
        st.write(f"总训练次数: {training_stats.get('total_trainings', 0)}")

        if training_stats.get('total_trainings', 0) > 0:
            st.write(f"最佳准确率: {training_stats.get('best_accuracy', 0):.4f}")
            st.write(f"平均准确率: {training_stats.get('avg_accuracy', 0):.4f}")

            fig = trainer.plot_training_history()
            if fig:
                st.pyplot(fig)

    with tab3:
        st.subheader("模型评估")
        if trainer.is_trained:
            report = trainer.get_classification_report()
            st.text(report)
        else:
            st.info("请先训练模型")


def history_page():
    st.header("📜 问诊历史")

    engine = get_consultation_engine()
    sessions = engine.get_history_sessions()

    if not sessions:
        st.info("暂无问诊历史")
        return

    session_ids = [f"{s['session_id']} - {s['start_time'][:19]}" for s in sessions]
    selected = st.selectbox("选择问诊记录", session_ids)

    if selected:
        session_id = selected.split(" - ")[0]
        detail = engine.get_session_detail(session_id)
        if detail:
            st.subheader("问诊详情")
            st.json(detail)


def overview_page():
    st.header("📈 系统概览")

    engine = get_consultation_engine()
    stats = engine.get_statistics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("已知疾病数", stats.get('known_diseases_count', 0))
    col2.metric("问诊总次数", stats.get('total_consultations', 0))
    col3.metric("模型状态", "已训练" if stats.get('model_trained', False) else "未训练")

    training_stats = stats.get('training_stats', {})
    col4.metric("训练次数", training_stats.get('total_trainings', 0))

    st.markdown("---")

    diseases = stats.get('known_diseases', [])
    if diseases:
        st.subheader("已知疾病列表")
        st.write(", ".join(diseases))

    st.markdown("---")
    st.subheader("系统架构")
    st.markdown("""
    - **数据层**: 标准医疗问诊数据集，支持CSV导入导出
    - **NLP处理**: 中文分词、停用词过滤、症状归一化
    - **模型训练**: 朴素贝叶斯、逻辑回归、随机森林
    - **推理引擎**: 智能问诊、症状识别、风险判断
    - **前端交互**: Streamlit 简洁易用的界面
    """)


if __name__ == "__main__":
    main()
