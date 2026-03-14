import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.cuda.amp import autocast
import jieba
import numpy as np
import pandas as pd
import pickle
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from copy import deepcopy

warnings.filterwarnings('ignore')

# 设置中文字体（解决可视化中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 全局配置 =====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 12345
torch.manual_seed(SEED)
np.random.seed(SEED)

# 路径配置
CSV_PATH = "ChnSentiCorp_htl_all.csv"
CACHE_PATH = "graph_cache.pkl"
MODEL_SAVE_PATH = "best_textgcn_model.pth"  # 训练好的参数文件
PLOT_SAVE_PATH = "train_result.png"

# 模型参数（必须和训练时一致）
TEXT_MAX_LEN = 60
HIDDEN_DIM = 128
NUM_LAYERS = 4
DROPOUT_RATE = 0.3


# ===================== 2. 数据加载与预处理 =====================
def load_chnsenticorp(csv_path):
    """加载数据集（返回文本+标签，用于后续分析）"""
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except:
        df = pd.read_csv(csv_path, encoding='gbk')

    if "review" in df.columns and "label" in df.columns:
        text_col, label_col = "review", "label"
    elif "text" in df.columns and "label" in df.columns:
        text_col, label_col = "text", "label"
    else:
        raise ValueError(f"不支持的列名：{df.columns.tolist()}")

    df = df.dropna(subset=[text_col, label_col])
    df = df[df[label_col].isin([0, 1])]
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(int).tolist()

    print(f"数据集加载完成：{len(texts)}条样本，正面{sum(labels)}条，负面{len(labels) - sum(labels)}条")
    return texts, labels, df


def preprocess_text(text):
    stop_words = {'，', '。', '！', '？', '：', '；', '、', '（', '）', ' ', '\n', '\t',
                  '的', '了', '在', '是', '我', '有', '和', '就', '不', '都', '一'}
    words = jieba.lcut(text)[:TEXT_MAX_LEN]
    words = [w for w in words if w.strip() and w not in stop_words and len(w) > 1]
    return words if words else ['空文本']


def build_text_graph(text_words, label, w2v_model):
    """构建文本图（适配批量训练）"""
    node_features = []
    for word in text_words:
        if word in w2v_model.wv:
            node_features.append(w2v_model.wv[word])
        else:
            node_features.append(np.zeros(128))
    x = torch.tensor(node_features, dtype=torch.float)

    n_nodes = len(text_words)
    if n_nodes <= 1:
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    else:
        i = np.arange(n_nodes)
        j = np.minimum(i + 1, n_nodes - 1)
        edge_index = np.vstack([np.concatenate([i, j]), np.concatenate([j, i])])
        edge_index = torch.tensor(edge_index, dtype=torch.long)

    y = torch.tensor([label], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def prepare_dataset(force_rebuild=False):
    """数据准备（返回loader+原始文本标签，用于测试和分析）"""
    texts, labels, df = load_chnsenticorp(CSV_PATH)

    if os.path.exists(CACHE_PATH) and not force_rebuild:
        print("加载缓存的图数据...")
        with open(CACHE_PATH, 'rb') as f:
            graph_dataset = pickle.load(f)
    else:
        print("预处理文本并构建图数据...")
        processed_texts = [preprocess_text(t) for t in texts]

        w2v_model = Word2Vec(
            sentences=processed_texts,
            vector_size=128,
            window=5,
            min_count=2,
            workers=8,
            epochs=15,
            seed=SEED
        )

        graph_dataset = []
        for words, label in zip(processed_texts, labels):
            graph = build_text_graph(words, label, w2v_model)
            graph_dataset.append(graph)

        with open(CACHE_PATH, 'wb') as f:
            pickle.dump(graph_dataset, f)
        print("图数据缓存完成！")

    # 分层划分（保存索引，用于后续匹配原始文本）
    train_idx, test_idx = train_test_split(
        range(len(graph_dataset)),
        test_size=0.15,
        random_state=SEED,
        stratify=labels
    )
    train_graphs = [graph_dataset[i] for i in train_idx]
    test_graphs = [graph_dataset[i] for i in test_idx]

    # 保存测试集的原始文本和标签（用于分析）
    test_texts = [texts[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]

    train_loader = DataLoader(train_graphs, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)

    print(f"数据准备完成：训练集{len(train_graphs)}，测试集{len(test_graphs)}")
    return train_loader, test_loader, test_texts, test_labels


# ===================== 3. GCN模型（和训练时一致） =====================
class DeepTextGCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 多层GCN（带残差连接）
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(128, HIDDEN_DIM))  # 128→128
        for _ in range(NUM_LAYERS - 2):
            self.convs.append(GCNConv(HIDDEN_DIM, HIDDEN_DIM))  # 128→128
        self.convs.append(GCNConv(HIDDEN_DIM, 64))  # 最后一层输出64维

        # 批归一化
        self.bns = torch.nn.ModuleList([
            torch.nn.BatchNorm1d(HIDDEN_DIM) for _ in range(NUM_LAYERS - 1)
        ])
        self.bns.append(torch.nn.BatchNorm1d(64))  # 适配最后一层64维

        # 全连接层：拼接后是128维（64+64）→ 64 → 2
        self.fc1 = torch.nn.Linear(128, 64)
        self.fc2 = torch.nn.Linear(64, 2)

        # 正则化
        self.dropout = torch.nn.Dropout(DROPOUT_RATE)
        self.relu = F.relu

    def forward(self, x, edge_index, batch):
        """
        适配批量训练的前向传播
        batch：PyG自动生成的batch索引，标识每个节点属于哪个图
        """
        # 多层GCN+残差
        for i, conv in enumerate(self.convs[:-1]):
            residual = x
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = self.relu(x)
            x = self.dropout(x)
            # 确保残差连接维度匹配
            if x.shape == residual.shape:
                x = x + residual * 0.5

        # 最后一层GCN
        x = self.convs[-1](x, edge_index)
        x = self.bns[-1](x)
        x = self.relu(x)

        # 对每个图单独池化（而非整个batch）
        x_mean = global_mean_pool(x, batch)  # [batch_size, 64]
        x_max = global_max_pool(x, batch)  # [batch_size, 64]

        # 拼接多尺度特征 [batch_size, 128]
        x = torch.cat([x_mean, x_max], dim=1)

        # 分类头
        x = self.fc1(x)  # [batch_size, 64]
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)  # [batch_size, 2]

        return x


# ===================== 4. 评估函数（保留分析功能） =====================
@torch.no_grad()
def evaluate(model, loader, return_preds=False):
    """评估（可选返回预测结果，用于后续分析）"""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        batch = batch.to(DEVICE)
        out = model(batch.x, batch.edge_index, batch.batch)
        pred = out.argmax(dim=1)
        correct += (pred == batch.y).sum().item()
        total += batch.num_graphs

        if return_preds:
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())

    acc = correct / total
    if return_preds:
        return acc, all_preds, all_labels
    return acc


def analyze_test_results(test_texts, test_labels, test_preds):
    """分析测试集结果：混淆矩阵+错误案例"""
    # 1. 混淆矩阵
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['负面', '正面'],
                yticklabels=['负面', '正面'])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('测试集混淆矩阵')
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 2. 分类报告
    print("\n===== 测试集分类报告 =====")
    print(classification_report(test_labels, test_preds, target_names=['负面', '正面']))

    # 3. 错误案例分析（随机展示5个）
    error_indices = [i for i, (y_true, y_pred) in enumerate(zip(test_labels, test_preds)) if y_true != y_pred]
    print(f"\n===== 错误案例分析（共{len(error_indices)}个错误） =====")
    for i in range(min(5, len(error_indices))):
        idx = error_indices[i]
        print(f"文本：{test_texts[idx][:50]}...")
        print(
            f"真实标签：{'正面' if test_labels[idx] == 1 else '负面'}，预测标签：{'正面' if test_preds[idx] == 1 else '负面'}\n")


# ===================== 5. 自定义文本预测（核心功能） =====================
def load_model_and_predict(text):
    """加载保存的模型，预测自定义文本"""
    # 加载模型（核心修改：直接加载训练好的参数）
    model = DeepTextGCN().to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
        print(f"成功加载预训练模型：{MODEL_SAVE_PATH}")
    except FileNotFoundError:
        raise FileNotFoundError(f"模型参数文件 {MODEL_SAVE_PATH} 不存在，请确认文件路径！")

    model.eval()

    # 预处理文本
    words = preprocess_text(text)
    # 构建临时词向量（预测用）
    w2v_model = Word2Vec(sentences=[words], vector_size=128, window=3, min_count=1)
    # 构建图
    graph = build_text_graph(words, 0, w2v_model)
    graph = graph.to(DEVICE)
    # 单样本的batch参数（全0）
    batch = torch.zeros(graph.x.shape[0], dtype=torch.long).to(DEVICE)

    # 预测（带置信度）
    with torch.no_grad(), autocast():
        out = model(graph.x, graph.edge_index, batch)
        pred = out.argmax(dim=1).item()
        prob = F.softmax(out, dim=1)[0][pred].item()

    sentiment = "正面" if pred == 1 else "负面"
    return sentiment, prob


# ===================== 主程序执行 =====================
if __name__ == "__main__":
    # 1. 加载数据（用于测试集分析，可选）
    print("===== 加载数据并准备测试集 =====")
    train_loader, test_loader, test_texts, test_labels = prepare_dataset()

    # 2. 加载预训练模型
    model = DeepTextGCN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    model.eval()
    print(f"成功加载预训练模型：{MODEL_SAVE_PATH}")

    # 3. 测试集评估与分析（保留原功能）
    final_acc, test_preds, test_true = evaluate(model, test_loader, return_preds=True)
    print(f"\n测试集准确率：{final_acc:.4f}")
    analyze_test_results(test_texts, test_true, test_preds)

    # 4. 自定义文本定性验证（核心预测功能）
    print("\n===== 自定义文本预测（定性验证） =====")
    custom_texts = [
        "这家酒店服务超级好，房间干净又宽敞，下次还来！",
        "空调坏了一整晚，前台态度极差，体验感为零",
        "菜品味道不错，但上菜速度有点慢",
        "性价比太低，设施老旧，不推荐入住",
        "早餐种类丰富，位置也很方便，整体很满意",
        "隔音效果太差，隔壁说话都能听见，根本睡不好",
        "这个地方真偏僻，连个便利店都没有",
        "这个纸卖的太贵了，这么黑心？"
    ]

    for text in custom_texts:
        sentiment, confidence = load_model_and_predict(text)
        print(f"文本：{text}")
        print(f"预测结果：{sentiment} | 置信度：{confidence:.4f}\n")