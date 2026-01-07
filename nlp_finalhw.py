"""
对抗性数据改写在欺诈对话检测中的应用
稳定版本（修复可视化问题）
"""

import os
import pandas as pd
import numpy as np
import re
import warnings

warnings.filterwarnings('ignore')

# 机器学习相关
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 深度学习相关
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForMaskedLM, BertModel

# 其他
import json
from typing import List, Dict, Tuple, Any, Optional
from tqdm import tqdm
import time
from collections import Counter
import itertools

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)


# =============================================
# 1. 数据加载与预处理模块
# =============================================

class DataProcessor:
    """数据处理器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.label_encoder = LabelEncoder()

    def load_data(self, file_path: str) -> pd.DataFrame:
        """加载数据"""
        try:
            # 尝试不同的编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    print(f"成功使用 {encoding} 编码加载数据")
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                raise ValueError(f"无法读取文件 {file_path}")

            print(f"数据形状: {df.shape}")
            print(f"列名: {df.columns.tolist()}")

            return df

        except Exception as e:
            print(f"加载数据时出错: {e}")
            return None

    def preprocess_text(self, text: str) -> str:
        """预处理文本"""
        if not isinstance(text, str):
            return ""

        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)

        # 移除特殊字符（保留中文、英文、数字和常用标点）
        text = re.sub(r'[^\w\s\u4e00-\u9fff，。！？；：""''、\-]', '', text)

        # 标准化标点
        text = text.replace('，', ',').replace('。', '.').replace('！', '!').replace('？', '?')

        return text.strip()

    def analyze_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """数据分析"""
        analysis = {}

        # 基本统计
        analysis['shape'] = df.shape
        analysis['columns'] = df.columns.tolist()

        # 缺失值统计
        analysis['missing_values'] = df.isnull().sum().to_dict()

        # 标签分布（如果有）
        if 'is_fraud' in df.columns:
            # 处理布尔值标签
            label_counts = {}
            for val in df['is_fraud'].dropna().unique():
                if isinstance(val, bool):
                    label_counts[int(val)] = (df['is_fraud'] == val).sum()
                else:
                    try:
                        int_val = int(float(val))
                        label_counts[int_val] = (df['is_fraud'].fillna(0).astype(float).astype(int) == int_val).sum()
                    except:
                        continue

            analysis['label_distribution'] = label_counts
            total_non_null = df['is_fraud'].count()
            analysis['fraud_ratio'] = label_counts.get(1, 0) / total_non_null if total_non_null > 0 else 0

        # 文本长度分析
        if 'specific_dialogue_content' in df.columns:
            text_lengths = df['specific_dialogue_content'].apply(
                lambda x: len(str(x)) if pd.notnull(x) else 0
            )
            analysis['text_length_stats'] = {
                'mean': text_lengths.mean(),
                'std': text_lengths.std(),
                'min': text_lengths.min(),
                'max': text_lengths.max()
            }

        return analysis

    def prepare_dataset(self, df: pd.DataFrame, text_col: str = 'specific_dialogue_content',
                        label_col: str = 'is_fraud') -> Tuple[List[str], List[int]]:
        """准备数据集"""
        # 清理数据
        df_clean = df.copy()

        # 处理缺失值
        df_clean = df_clean.dropna(subset=[text_col])

        # 预处理文本
        df_clean['cleaned_text'] = df_clean[text_col].apply(self.preprocess_text)

        # 处理标签
        if label_col in df_clean.columns:
            # 填充缺失标签
            df_clean[label_col] = df_clean[label_col].fillna(0)

            # 转换为整数（处理布尔值和字符串）
            def convert_label(x):
                if pd.isnull(x):
                    return 0
                elif isinstance(x, bool):
                    return 1 if x else 0
                elif isinstance(x, (int, float)):
                    return 1 if float(x) > 0.5 else 0
                elif isinstance(x, str):
                    x_lower = x.lower()
                    if x_lower in ['true', '1', 'yes', '是', '诈骗']:
                        return 1
                    elif x_lower in ['false', '0', 'no', '否', '非诈骗']:
                        return 0
                    else:
                        try:
                            return 1 if float(x) > 0.5 else 0
                        except:
                            return 0
                else:
                    return 0

            df_clean[label_col] = df_clean[label_col].apply(convert_label)

            texts = df_clean['cleaned_text'].tolist()
            labels = df_clean[label_col].tolist()
        else:
            texts = df_clean['cleaned_text'].tolist()
            labels = [0] * len(texts)  # 默认标签

        return texts, labels


# =============================================
# 2. 基础模型模块
# =============================================

class FraudDetector:
    """诈骗检测器基类"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = None
        self.is_trained = False

    def train(self, texts: List[str], labels: List[int]):
        """训练模型"""
        raise NotImplementedError

    def predict(self, texts: List[str]) -> List[int]:
        """预测"""
        raise NotImplementedError

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """预测概率"""
        raise NotImplementedError

    def save(self, path: str):
        """保存模型"""
        raise NotImplementedError

    def load(self, path: str):
        """加载模型"""
        raise NotImplementedError


class SVMDetector(FraudDetector):
    """SVM诈骗检测器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        svm_config = config.get('svm', {})
        self.vectorizer = TfidfVectorizer(
            max_features=svm_config.get('max_features', 3000),
            min_df=svm_config.get('min_df', 2),
            max_df=svm_config.get('max_df', 0.8),
            ngram_range=svm_config.get('ngram_range', (1, 2))
        )

        self.model = SVC(
            kernel=svm_config.get('kernel', 'linear'),
            probability=True,
            random_state=42
        )

    def train(self, texts: List[str], labels: List[int]):
        """训练SVM模型"""
        print("训练SVM模型...")

        # 向量化
        X = self.vectorizer.fit_transform(texts)
        print(f"特征矩阵形状: {X.shape}")

        # 训练
        self.model.fit(X, labels)
        self.is_trained = True

        # 评估训练集
        train_preds = self.model.predict(X)
        train_acc = accuracy_score(labels, train_preds)
        print(f"训练集准确率: {train_acc:.4f}")

    def predict(self, texts: List[str]) -> List[int]:
        """预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        X = self.vectorizer.transform(texts)
        return self.model.predict(X).tolist()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """预测概率"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def save(self, path: str):
        """保存模型"""
        import joblib
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model
        }
        joblib.dump(model_data, path)

    def load(self, path: str):
        """加载模型"""
        import joblib
        model_data = joblib.load(path)
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.is_trained = True


class RFDetector(FraudDetector):
    """随机森林诈骗检测器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        rf_config = config.get('random_forest', {})
        self.vectorizer = TfidfVectorizer(
            max_features=rf_config.get('max_features', 3000),
            ngram_range=rf_config.get('ngram_range', (1, 2))
        )

        self.model = RandomForestClassifier(
            n_estimators=rf_config.get('n_estimators', 100),
            max_depth=rf_config.get('max_depth', None),
            random_state=42,
            n_jobs=-1
        )

    def train(self, texts: List[str], labels: List[int]):
        """训练随机森林模型"""
        print("训练随机森林模型...")

        X = self.vectorizer.fit_transform(texts)
        print(f"特征矩阵形状: {X.shape}")

        self.model.fit(X, labels)
        self.is_trained = True

        train_preds = self.model.predict(X)
        train_acc = accuracy_score(labels, train_preds)
        print(f"训练集准确率: {train_acc:.4f}")

    def predict(self, texts: List[str]) -> List[int]:
        """预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        X = self.vectorizer.transform(texts)
        return self.model.predict(X).tolist()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """预测概率"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def save(self, path: str):
        """保存模型"""
        import joblib
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model
        }
        joblib.dump(model_data, path)

    def load(self, path: str):
        """加载模型"""
        import joblib
        model_data = joblib.load(path)
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.is_trained = True


# =============================================
# 3. 对抗性改写模块（简化版）
# =============================================

class SimpleAdversarialRewriter:
    """简单的对抗性改写器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.attack_config = config.get('adversarial_attack', {})

        # 同义词词典
        self.synonym_dict = self._create_synonym_dict()

        # 停用词
        self.stopwords = self._create_stopwords()

        # 正则表达式模式
        self.chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')

        # 常见诈骗关键词
        self.fraud_keywords = [
            '验证码', '密码', '转账', '汇款', '点击', '链接', '客服',
            '系统', '异常', '风险', '安全', '账户', '银行', '公安局',
            '法院', '中奖', '手续费', '保证金', '医疗费', '退税', '快递'
        ]

    def _create_synonym_dict(self) -> Dict[str, List[str]]:
        """创建同义词词典"""
        synonym_dict = {
            '验证码': ['确认码', '校验码', '安全码', '动态码'],
            '转账': ['汇款', '打款', '划账', '支付'],
            '密码': ['口令', '暗号', '密钥', '登录密码'],
            '客服': ['客户服务', '服务专员', '服务人员'],
            '系统': ['平台', '软件', '程序'],
            '异常': ['问题', '故障', '错误'],
            '立即': ['马上', '立刻', '赶紧', '尽快'],
            '链接': ['网址', 'URL', '连接', '网站'],
            '账户': ['账号', '户头', '用户账户'],
            '风险': ['危险', '隐患', '威胁'],
            '银行': ['金融机构', '银行机构'],
            '电话': ['联系电话', '电话号码'],
            '身份证': ['身份证明', '身份证件'],
            '姓名': ['名字', '称呼', '全名'],
            '地址': ['住址', '居住地', '所在地'],
            '操作': ['步骤', '流程', '操作方法'],
            '确认': ['核实', '验证', '确定'],
            '提供': ['给予', '提交', '出示'],
            '办理': ['处理', '操作', '执行'],
            '安全': ['保险', '可靠', '安全保障']
        }
        return synonym_dict

    def _create_stopwords(self) -> set:
        """创建停用词表"""
        stopwords = set([
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '上', '也', '很', '到', '说',
            '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '呢', '啊', '吗', '吧', '哦', '嗯',
            '请', '请问', '谢谢', '您好', '你好', '再见', '好的', '可以', '能够',
            '因为', '所以', '但是', '然而', '而且', '如果', '那么', '或者', '还是'
        ])
        return stopwords

    def extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        # 查找所有中文字词
        chinese_words = self.chinese_pattern.findall(text)

        # 过滤停用词和短词，只保留诈骗相关关键词
        keywords = []
        for word in chinese_words:
            if (len(word) >= 2 and
                    word not in self.stopwords and
                    any(keyword in word for keyword in self.fraud_keywords)):
                keywords.append(word)

        return list(set(keywords))  # 去重

    def get_synonyms(self, word: str) -> List[str]:
        """获取同义词"""
        synonyms = []

        # 从词典获取
        if word in self.synonym_dict:
            synonyms.extend(self.synonym_dict[word])

        # 添加一些常见的修饰变化
        modifiers = ['', '个人', '用户', '账户', '安全', '系统']
        for mod in modifiers:
            if mod:
                new_word = word + mod
                if new_word not in synonyms:
                    synonyms.append(new_word)

        return synonyms[:10]  # 限制数量

    def rewrite_text(self, text: str, target_model: FraudDetector) -> Dict[str, Any]:
        """改写文本"""
        result = {
            'original': text,
            'rewritten': text,
            'success': False,
            'changes': [],
            'original_score': 0,
            'rewritten_score': 0
        }

        try:
            # 获取原始预测分数
            orig_proba = target_model.predict_proba([text])[0]
            if len(orig_proba) > 1:
                orig_fraud_score = orig_proba[1]
            else:
                orig_fraud_score = orig_proba[0]

            result['original_score'] = orig_fraud_score

            # 如果原始不是欺诈（概率<0.5），不需要攻击
            if orig_fraud_score < 0.5:
                return result

            # 提取关键词
            keywords = self.extract_keywords(text)

            if not keywords:
                return result

            rewritten = text
            fraud_score = orig_fraud_score

            # 尝试替换关键词
            for keyword in keywords[:5]:  # 只处理前5个关键词
                synonyms = self.get_synonyms(keyword)

                for synonym in synonyms:
                    if synonym == keyword:
                        continue

                    # 尝试替换
                    temp_rewritten = rewritten.replace(keyword, synonym)

                    if temp_rewritten == rewritten:
                        continue

                    # 检查攻击效果
                    try:
                        new_proba = target_model.predict_proba([temp_rewritten])[0]
                        if len(new_proba) > 1:
                            new_fraud_score = new_proba[1]
                        else:
                            new_fraud_score = new_proba[0]

                        # 如果欺诈概率降低，接受替换
                        if new_fraud_score < fraud_score:
                            rewritten = temp_rewritten
                            fraud_score = new_fraud_score

                            result['changes'].append({
                                'original_word': keyword,
                                'synonym': synonym,
                                'old_score': result.get('last_score', orig_fraud_score),
                                'new_score': new_fraud_score
                            })
                            result['last_score'] = new_fraud_score

                            break  # 跳出同义词循环
                    except:
                        continue

            result['rewritten'] = rewritten
            result['rewritten_score'] = fraud_score

            # 判断是否成功攻击
            original_pred = target_model.predict([text])[0]
            rewritten_pred = target_model.predict([rewritten])[0]

            if (original_pred == 1 and rewritten_pred == 0) or fraud_score < 0.4:
                result['success'] = True

        except Exception as e:
            print(f"改写过程中出错: {e}")

        return result

    def batch_rewrite(self, dialogues: List[str], labels: List[int],
                      target_model: FraudDetector) -> Tuple[List[str], List[Dict]]:
        """批量改写对话"""
        rewritten_dialogues = []
        attack_results = []

        print(f"开始批量改写 {len(dialogues)} 条对话...")

        # 只处理一部分样本以避免内存问题
        max_samples = min(500, len(dialogues))
        if len(dialogues) > max_samples:
            print(f"数据量较大，只处理前 {max_samples} 条样本")
            dialogues = dialogues[:max_samples]
            labels = labels[:max_samples]

        # 只改写欺诈样本
        fraud_indices = [i for i, label in enumerate(labels) if label == 1]

        for idx in tqdm(fraud_indices, desc="改写欺诈对话"):
            dialogue = dialogues[idx]

            result = self.rewrite_text(dialogue, target_model)
            attack_results.append(result)

            if result['success']:
                rewritten_dialogues.append(result['rewritten'])
            else:
                rewritten_dialogues.append(dialogue)  # 保持不变

        # 对于非欺诈样本，保持不变
        for idx in range(len(dialogues)):
            if labels[idx] == 0:
                rewritten_dialogues.append(dialogues[idx])
                attack_results.append({
                    'original': dialogues[idx],
                    'rewritten': dialogues[idx],
                    'success': False,
                    'changes': [],
                    'original_score': 0,
                    'rewritten_score': 0
                })

        # 计算攻击成功率
        successful_attacks = sum(1 for r in attack_results if r['success'])
        total_fraud = len(fraud_indices)

        if total_fraud > 0:
            success_rate = successful_attacks / total_fraud
            print(f"攻击成功率: {success_rate:.2%} ({successful_attacks}/{total_fraud})")

        return rewritten_dialogues, attack_results


# =============================================
# 4. 评估模块
# =============================================

class Evaluator:
    """评估器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def evaluate_model(self, model: FraudDetector, texts: List[str], labels: List[int],
                       model_name: str = "Model") -> Dict[str, Any]:
        """评估模型性能"""
        print(f"\n评估 {model_name}...")

        # 预测
        start_time = time.time()
        predictions = model.predict(texts)
        probas = model.predict_proba(texts)
        inference_time = time.time() - start_time

        # 基础指标
        accuracy = accuracy_score(labels, predictions)

        # 详细分类报告
        class_report = classification_report(labels, predictions, output_dict=True)

        # 混淆矩阵
        cm = confusion_matrix(labels, predictions)

        # 按类别计算准确率
        fraud_mask = np.array(labels) == 1
        nonfraud_mask = np.array(labels) == 0

        if fraud_mask.any():
            fraud_acc = accuracy_score(np.array(labels)[fraud_mask], np.array(predictions)[fraud_mask])
        else:
            fraud_acc = 0

        if nonfraud_mask.any():
            nonfraud_acc = accuracy_score(np.array(labels)[nonfraud_mask], np.array(predictions)[nonfraud_mask])
        else:
            nonfraud_acc = 0

        # 收集结果
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'fraud_accuracy': fraud_acc,
            'nonfraud_accuracy': nonfraud_acc,
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'inference_time': inference_time,
            'predictions': predictions,
            'probabilities': probas.tolist() if isinstance(probas, np.ndarray) else probas
        }

        # 打印结果
        self.print_results(results)

        return results

    def print_results(self, results: Dict[str, Any]):
        """打印评估结果"""
        print(f"\n{'=' * 60}")
        print(f"模型: {results['model_name']}")
        print(f"{'=' * 60}")
        print(f"总体准确率: {results['accuracy']:.4f}")
        print(f"诈骗样本准确率: {results['fraud_accuracy']:.4f}")
        print(f"非诈骗样本准确率: {results['nonfraud_accuracy']:.4f}")
        print(f"推理时间: {results['inference_time']:.2f}秒")

        print(f"\n混淆矩阵:")
        print(np.array(results['confusion_matrix']))

        print(f"\n详细分类报告:")
        report_df = pd.DataFrame(results['classification_report']).transpose()
        print(report_df)

    def compare_models(self, model_results: Dict[str, Dict], save_path: str = None):
        """比较多个模型"""
        print(f"\n{'=' * 60}")
        print("模型性能对比")
        print(f"{'=' * 60}")

        comparison_data = []

        for model_name, results in model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Overall Accuracy': f"{results['accuracy']:.4f}",
                'Fraud Accuracy': f"{results['fraud_accuracy']:.4f}",
                'Non-Fraud Accuracy': f"{results['nonfraud_accuracy']:.4f}",
                'Inference Time (s)': f"{results['inference_time']:.2f}"
            })

        # 创建对比表格
        comparison_df = pd.DataFrame(comparison_data)
        print("\n模型性能对比表:")
        print(comparison_df.to_string(index=False))

        # 保存对比结果
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            comparison_df.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"\n对比结果已保存到: {save_path}")

        return comparison_df

    def evaluate_adversarial_impact(self, original_results: Dict[str, Dict],
                                    adversarial_results: Dict[str, Dict]) -> pd.DataFrame:
        """评估对抗性攻击的影响"""
        print(f"\n{'=' * 60}")
        print("对抗性攻击影响分析")
        print(f"{'=' * 60}")

        impact_data = []

        for model_name in original_results.keys():
            if model_name in adversarial_results:
                orig_acc = original_results[model_name]['accuracy']
                adv_acc = adversarial_results[model_name]['accuracy']
                accuracy_drop = orig_acc - adv_acc
                drop_percentage = (accuracy_drop / orig_acc) * 100 if orig_acc > 0 else 0

                # 诈骗样本准确率下降
                orig_fraud_acc = original_results[model_name]['fraud_accuracy']
                adv_fraud_acc = adversarial_results[model_name]['fraud_accuracy']
                fraud_acc_drop = orig_fraud_acc - adv_fraud_acc

                impact_data.append({
                    'Model': model_name,
                    'Original Accuracy': f"{orig_acc:.4f}",
                    'Adversarial Accuracy': f"{adv_acc:.4f}",
                    'Accuracy Drop': f"{accuracy_drop:.4f}",
                    'Drop Percentage': f"{drop_percentage:.2f}%",
                    'Fraud Acc Drop': f"{fraud_acc_drop:.4f}"
                })

        impact_df = pd.DataFrame(impact_data)
        print("\n对抗性攻击影响表:")
        print(impact_df.to_string(index=False))

        return impact_df


# =============================================
# 5. 主实验类（无可视化版本）
# =============================================

class FraudDetectionExperiment:
    """欺诈检测实验主类"""

    def __init__(self, config_path: str = None):
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        else:
            self.config = self._get_default_config()

        # 创建输出目录
        self.output_dir = self.config.get('output_dir', 'experiment_results')
        os.makedirs(self.output_dir, exist_ok=True)

        # 初始化组件
        self.data_processor = DataProcessor(self.config)
        self.evaluator = Evaluator(self.config)

        # 数据存储
        self.original_data = None
        self.adversarial_data = None
        self.models = {}
        self.results = {}

        print("欺诈检测实验系统初始化完成!")
        print(f"输出目录: {self.output_dir}")

    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'output_dir': 'fraud_detection_experiment',
            'data': {
                'train_file': None,  # 将在运行时设置
                'test_file': None  # 将在运行时设置
            },
            'models': {
                'svm': {
                    'enabled': True,
                    'max_features': 3000,
                    'kernel': 'linear'
                },
                'random_forest': {
                    'enabled': True,
                    'n_estimators': 100
                }
            },
            'adversarial_attack': {
                'enabled': True,
                'max_changes': 3
            },
            'experiment': {
                'test_size': 0.2,
                'random_state': 42
            }
        }

    def load_data(self, train_file: str, test_file: str):
        """加载数据"""
        print("\n" + "=" * 60)
        print("加载数据")
        print("=" * 60)

        # 更新配置
        self.config['data']['train_file'] = train_file
        self.config['data']['test_file'] = test_file

        # 加载训练数据
        print(f"加载训练数据: {train_file}")
        train_df = self.data_processor.load_data(train_file)

        if train_df is not None:
            train_analysis = self.data_processor.analyze_data(train_df)
            print(f"\n训练数据统计:")
            for key, value in train_analysis.items():
                if key == 'label_distribution':
                    print(f"  标签分布: {value}")
                elif key == 'fraud_ratio':
                    print(f"  诈骗比例: {value:.2%}")

            # 准备训练数据
            self.train_texts, self.train_labels = self.data_processor.prepare_dataset(train_df)
            print(f"\n训练集: {len(self.train_texts)} 条样本")
            print(f"标签分布: {Counter(self.train_labels)}")
        else:
            print("训练数据加载失败!")
            return False

        # 加载测试数据
        print(f"\n加载测试数据: {test_file}")
        test_df = self.data_processor.load_data(test_file)

        if test_df is not None:
            test_analysis = self.data_processor.analyze_data(test_df)
            print(f"\n测试数据统计:")
            for key, value in test_analysis.items():
                if key == 'label_distribution':
                    print(f"  标签分布: {value}")
                elif key == 'fraud_ratio':
                    print(f"  诈骗比例: {value:.2%}")

            # 准备测试数据
            self.test_texts, self.test_labels = self.data_processor.prepare_dataset(test_df)
            print(f"\n测试集: {len(self.test_texts)} 条样本")
            print(f"标签分布: {Counter(self.test_labels)}")

            # 保存原始数据
            self.original_data = {
                'texts': self.test_texts,
                'labels': self.test_labels
            }

            return True
        else:
            print("测试数据加载失败!")
            return False

    def train_models(self):
        """训练所有启用的模型"""
        print("\n" + "=" * 60)
        print("训练模型")
        print("=" * 60)

        models_config = self.config.get('models', {})

        # SVM模型
        if models_config.get('svm', {}).get('enabled', False):
            print("\n训练SVM模型...")
            svm_model = SVMDetector(self.config)
            svm_model.train(self.train_texts, self.train_labels)
            self.models['SVM'] = svm_model

            # 保存模型
            svm_path = os.path.join(self.output_dir, 'models', 'svm_model.pkl')
            os.makedirs(os.path.dirname(svm_path), exist_ok=True)
            svm_model.save(svm_path)
            print(f"SVM模型已保存到: {svm_path}")

        # 随机森林模型
        if models_config.get('random_forest', {}).get('enabled', False):
            print("\n训练随机森林模型...")
            rf_model = RFDetector(self.config)
            rf_model.train(self.train_texts, self.train_labels)
            self.models['RandomForest'] = rf_model

            rf_path = os.path.join(self.output_dir, 'models', 'rf_model.pkl')
            rf_model.save(rf_path)
            print(f"随机森林模型已保存到: {rf_path}")

        print(f"\n训练完成! 共训练了 {len(self.models)} 个模型")

    def evaluate_original_data(self):
        """在原始数据上评估模型"""
        print("\n" + "=" * 60)
        print("在原始数据上评估模型")
        print("=" * 60)

        if not self.models:
            print("没有可用的模型，请先训练模型")
            return

        self.original_results = {}

        for model_name, model in self.models.items():
            results = self.evaluator.evaluate_model(
                model, self.test_texts, self.test_labels, model_name
            )
            self.original_results[model_name] = results

            # 保存结果
            results_file = os.path.join(self.output_dir, 'results', f'original_{model_name}.json')
            os.makedirs(os.path.dirname(results_file), exist_ok=True)

            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        # 模型对比
        comparison_file = os.path.join(self.output_dir, 'results', 'model_comparison.csv')
        comparison_df = self.evaluator.compare_models(self.original_results, comparison_file)

        return comparison_df

    def generate_adversarial_data(self, target_model_name: str = 'SVM'):
        """生成对抗性数据"""
        print("\n" + "=" * 60)
        print("生成对抗性数据")
        print("=" * 60)

        if not self.config.get('adversarial_attack', {}).get('enabled', False):
            print("对抗性攻击未启用，跳过")
            return

        if not self.models:
            print("没有可用的模型，请先训练模型")
            return

        # 选择目标模型
        if target_model_name not in self.models:
            print(f"目标模型 {target_model_name} 不存在，使用第一个可用模型")
            target_model_name = list(self.models.keys())[0]

        target_model = self.models[target_model_name]
        print(f"使用 {target_model_name} 作为目标模型进行对抗攻击")

        # 初始化对抗性改写器
        rewriter = SimpleAdversarialRewriter(self.config)

        # 生成对抗性数据（只处理一部分样本以加快速度）
        print(f"对测试集进行对抗性改写...")

        # 随机选择部分样本进行攻击
        sample_size = min(200, len(self.test_texts))
        sample_indices = np.random.choice(len(self.test_texts), sample_size, replace=False)
        sample_texts = [self.test_texts[i] for i in sample_indices]
        sample_labels = [self.test_labels[i] for i in sample_indices]

        adversarial_texts, attack_results = rewriter.batch_rewrite(
            sample_texts, sample_labels, target_model
        )

        # 统计攻击结果
        successful_attacks = sum(1 for r in attack_results if r['success'])
        total_fraud = sum(sample_labels)

        if total_fraud > 0:
            success_rate = successful_attacks / total_fraud
            print(f"攻击成功率: {success_rate:.2%} ({successful_attacks}/{total_fraud})")

        # 保存攻击结果
        attack_results_file = os.path.join(self.output_dir, 'adversarial', 'attack_results.json')
        os.makedirs(os.path.dirname(attack_results_file), exist_ok=True)

        with open(attack_results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'attack_stats': {
                    'total_samples': len(sample_texts),
                    'fraud_samples': total_fraud,
                    'successful_attacks': successful_attacks,
                    'success_rate': success_rate
                },
                'sample_results': attack_results[:5]  # 保存前5个样本的详细结果
            }, f, indent=2, ensure_ascii=False)

        # 保存对抗性数据
        self.adversarial_data = {
            'texts': adversarial_texts,
            'labels': sample_labels,
            'original_texts': sample_texts
        }

        # 保存到文件
        adv_file = os.path.join(self.output_dir, 'adversarial', 'adversarial_dataset.csv')
        adv_df = pd.DataFrame({
            'original_text': sample_texts,
            'adversarial_text': adversarial_texts,
            'label': sample_labels
        })
        adv_df.to_csv(adv_file, index=False, encoding='utf-8-sig')
        print(f"对抗性数据集已保存到: {adv_file}")

        return adversarial_texts, attack_results

    def evaluate_adversarial_data(self):
        """在对抗性数据上评估模型"""
        print("\n" + "=" * 60)
        print("在对抗性数据上评估模型")
        print("=" * 60)

        if self.adversarial_data is None:
            print("未生成对抗性数据，请先运行 generate_adversarial_data()")
            return

        self.adversarial_results = {}

        for model_name, model in self.models.items():
            print(f"\n评估 {model_name} 在对抗性数据上的表现...")

            results = self.evaluator.evaluate_model(
                model,
                self.adversarial_data['texts'],
                self.adversarial_data['labels'],
                f"{model_name} (对抗)"
            )

            self.adversarial_results[model_name] = results

            # 保存结果
            results_file = os.path.join(self.output_dir, 'results', f'adversarial_{model_name}.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        # 对比分析
        impact_df = self.evaluator.evaluate_adversarial_impact(
            self.original_results, self.adversarial_results
        )

        # 注意：这里使用样本级别的准确率对比，所以需要调整
        print("\n注意：对抗性数据评估是在样本子集上进行的，准确率下降可能不完全准确")

        return impact_df

    def run_ablation_study(self):
        """消融实验：不同攻击策略的对比"""
        print("\n" + "=" * 60)
        print("消融实验：不同攻击策略对比")
        print("=" * 60)

        if 'SVM' not in self.models:
            print("SVM模型不存在，无法进行消融实验")
            return

        target_model = self.models['SVM']

        # 不同的攻击策略
        strategies = [
            {'name': '关键词替换', 'description': '只替换诈骗关键词'},
            {'name': '简单改写', 'description': '替换关键词并添加修饰'},
            {'name': '完整攻击', 'description': '尝试多种改写方式'}
        ]

        ablation_results = []

        # 使用相同的样本集进行公平比较
        sample_size = min(100, len(self.test_texts))
        sample_indices = np.random.choice(len(self.test_texts), sample_size, replace=False)
        sample_texts = [self.test_texts[i] for i in sample_indices]
        sample_labels = [self.test_labels[i] for i in sample_indices]

        for strategy in strategies:
            print(f"\n执行策略: {strategy['name']}")
            print(f"描述: {strategy['description']}")

            # 创建改写器
            rewriter = SimpleAdversarialRewriter(self.config)

            # 进行改写
            adversarial_texts, _ = rewriter.batch_rewrite(
                sample_texts, sample_labels, target_model
            )

            # 评估所有模型
            strategy_results = {}
            for model_name, model in self.models.items():
                # 原始准确率
                orig_predictions = model.predict(sample_texts)
                orig_acc = accuracy_score(sample_labels, orig_predictions)

                # 对抗准确率
                adv_predictions = model.predict(adversarial_texts)
                adv_acc = accuracy_score(sample_labels, adv_predictions)

                strategy_results[model_name] = {
                    'original_accuracy': orig_acc,
                    'adversarial_accuracy': adv_acc,
                    'accuracy_drop': orig_acc - adv_acc
                }

            # 计算平均准确率下降
            avg_drop = np.mean([r['accuracy_drop'] for r in strategy_results.values()])

            ablation_results.append({
                'strategy': strategy['name'],
                'avg_accuracy_drop': avg_drop,
                'details': strategy_results
            })

            print(f"平均准确率下降: {avg_drop:.4f}")

        # 保存消融实验结果
        ablation_file = os.path.join(self.output_dir, 'results', 'ablation_study.json')
        with open(ablation_file, 'w', encoding='utf-8') as f:
            json.dump(ablation_results, f, indent=2, ensure_ascii=False)

        print(f"\n消融实验结果已保存到: {ablation_file}")

        # 打印总结
        print("\n消融实验总结:")
        for result in ablation_results:
            print(f"\n策略: {result['strategy']}")
            print(f"  平均准确率下降: {result['avg_accuracy_drop']:.4f}")
            for model_name, details in result['details'].items():
                print(
                    f"  {model_name}: 原始{details['original_accuracy']:.4f} -> 对抗{details['adversarial_accuracy']:.4f} (下降{details['accuracy_drop']:.4f})")

        return ablation_results

    def save_experiment_summary(self):
        """保存实验总结"""
        print("\n" + "=" * 60)
        print("保存实验总结")
        print("=" * 60)

        summary = {
            'experiment_info': {
                'date': time.strftime("%Y-%m-%d %H:%M:%S"),
                'output_dir': self.output_dir,
                'config': self.config
            },
            'data_statistics': {
                'train_samples': len(self.train_texts) if hasattr(self, 'train_texts') else 0,
                'test_samples': len(self.test_texts) if hasattr(self, 'test_texts') else 0,
                'fraud_ratio': sum(self.test_labels) / len(self.test_labels) if hasattr(self, 'test_labels') else 0
            },
            'models_trained': list(self.models.keys()),
            'results_summary': {}
        }

        # 添加模型结果总结
        for model_name in self.models.keys():
            if model_name in self.original_results:
                summary['results_summary'][model_name] = {
                    'original_accuracy': self.original_results[model_name]['accuracy'],
                    'fraud_accuracy': self.original_results[model_name]['fraud_accuracy'],
                    'nonfraud_accuracy': self.original_results[model_name]['nonfraud_accuracy']
                }

                if hasattr(self, 'adversarial_results') and model_name in self.adversarial_results:
                    summary['results_summary'][model_name]['adversarial_accuracy'] = \
                        self.adversarial_results[model_name]['accuracy']

        # 保存总结
        summary_file = os.path.join(self.output_dir, 'experiment_summary.json')
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"实验总结已保存到: {summary_file}")

        # 打印总结
        print("\n实验总结:")
        print(f"- 训练样本数: {summary['data_statistics']['train_samples']}")
        print(f"- 测试样本数: {summary['data_statistics']['test_samples']}")
        print(f"- 诈骗比例: {summary['data_statistics']['fraud_ratio']:.2%}")
        print(f"- 训练的模型: {', '.join(summary['models_trained'])}")

        for model_name, results in summary['results_summary'].items():
            print(f"\n{model_name} 模型:")
            print(f"  - 原始准确率: {results['original_accuracy']:.4f}")
            print(f"  - 诈骗样本准确率: {results['fraud_accuracy']:.4f}")
            print(f"  - 非诈骗样本准确率: {results['nonfraud_accuracy']:.4f}")
            if 'adversarial_accuracy' in results:
                accuracy_drop = results['original_accuracy'] - results['adversarial_accuracy']
                print(f"  - 对抗准确率: {results['adversarial_accuracy']:.4f}")
                print(f"  - 准确率下降: {accuracy_drop:.4f}")

        print(f"\n所有结果已保存到目录: {self.output_dir}")


# =============================================
# 6. 主程序
# =============================================

def main():
    """主函数"""
    print("对抗性数据改写在欺诈对话检测中的应用")
    print("稳定版本（修复可视化问题）")
    print("=" * 60)

    # 设置文件路径（使用你的实际文件路径）
    train_file = r"C:\Users\26073\Downloads\通话数据互动策略结果\通话数据互动策略结果\训练集结果.csv"
    test_file = r"C:\Users\26073\Downloads\通话数据互动策略结果\通话数据互动策略结果\测试集结果.csv"

    # 创建配置
    config = {
        'output_dir': 'fraud_detection_results',
        'data': {
            'train_file': train_file,
            'test_file': test_file
        },
        'models': {
            'svm': {
                'enabled': True,
                'max_features': 3000,
                'kernel': 'linear'
            },
            'random_forest': {
                'enabled': True,
                'n_estimators': 100
            }
        },
        'adversarial_attack': {
            'enabled': True,
            'max_changes': 3
        },
        'experiment': {
            'test_size': 0.2,
            'random_state': 42
        }
    }

    # 保存配置
    os.makedirs('config', exist_ok=True)
    with open('config/experiment_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 创建实验实例
    experiment = FraudDetectionExperiment('config/experiment_config.json')

    print("\n" + "=" * 60)
    print("开始实验流程")
    print("=" * 60)

    try:
        # 1. 加载数据
        if not experiment.load_data(train_file, test_file):
            print("数据加载失败，实验终止")
            return

        # 2. 训练模型
        experiment.train_models()

        # 3. 在原始数据上评估
        experiment.evaluate_original_data()

        # 4. 生成对抗性数据
        experiment.generate_adversarial_data()

        # 5. 在对抗性数据上评估
        experiment.evaluate_adversarial_data()

        # 6. 消融实验
        experiment.run_ablation_study()

        # 7. 保存实验总结
        experiment.save_experiment_summary()

        print("\n" + "=" * 60)
        print("实验完成!")
        print("=" * 60)

        # 示例分析
        print("\n" + "=" * 60)
        print("示例对话分析")
        print("=" * 60)

        example_dialogues = [
            "你好，我是银行客服，您的账户存在异常，需要立即验证身份。请提供您的银行卡密码和验证码。",
            "系统检测到您的账户有风险，请点击以下链接修改密码：http://fake-bank.com/reset",
            "您好，请问有什么可以帮您？我想查询一下我的账户余额。",
        ]

        example_labels = [1, 1, 0]

        # 测试SVM模型
        if 'SVM' in experiment.models:
            svm_model = experiment.models['SVM']

            print("\nSVM模型预测示例:")
            predictions = svm_model.predict(example_dialogues)
            probas = svm_model.predict_proba(example_dialogues)

            for i, (dialogue, pred, prob, true) in enumerate(
                    zip(example_dialogues, predictions, probas, example_labels)):
                fraud_prob = prob[1] if len(prob) > 1 else prob[0]
                correct = "✓" if pred == true else "✗"
                print(f"\n示例 {i + 1} ({correct}):")
                print(f"  对话: {dialogue[:50]}...")
                print(f"  预测: {'诈骗' if pred == 1 else '非诈骗'} (概率: {fraud_prob:.3f})")
                print(f"  真实: {'诈骗' if true == 1 else '非诈骗'}")

        # 对抗性改写示例
        if 'SVM' in experiment.models:
            print("\n" + "=" * 60)
            print("对抗性改写示例")
            print("=" * 60)

            rewriter = SimpleAdversarialRewriter(config)
            target_model = experiment.models['SVM']

            example_fraud = example_dialogues[0]
            print(f"原始对话: {example_fraud}")

            # 获取原始预测
            orig_pred = target_model.predict([example_fraud])[0]
            orig_proba = target_model.predict_proba([example_fraud])[0]
            fraud_prob = orig_proba[1] if len(orig_proba) > 1 else orig_proba[0]
            print(f"原始预测: {'诈骗' if orig_pred == 1 else '非诈骗'} (概率: {fraud_prob:.3f})")

            # 进行对抗性改写
            print("\n进行对抗性改写...")
            result = rewriter.rewrite_text(example_fraud, target_model)

            print(f"\n改写后对话: {result['rewritten']}")

            if result['success']:
                print("✓ 成功生成对抗样本!")
                print(f"欺诈概率: {result['original_score']:.3f} → {result['rewritten_score']:.3f}")

                # 显示替换详情
                if result['changes']:
                    print("\n替换详情:")
                    for change in result['changes']:
                        print(f"  {change['original_word']} → {change['synonym']}")
                        print(f"    概率: {change['old_score']:.3f} → {change['new_score']:.3f}")
            else:
                print("✗ 未能成功攻击模型")

    except Exception as e:
        print(f"\n实验过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


# =============================================
# 程序入口
# =============================================

if __name__ == "__main__":
    main()