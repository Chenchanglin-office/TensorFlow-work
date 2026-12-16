"""
TensorFlow模型模块 - 定义岗位分配神经网络模型
包含模型构建、训练、评估、预测等功能
"""
import numpy as np
import pandas as pd
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger("job_allocation")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
    logger.info(f"TensorFlow版本: {tf.__version__}")
except ImportError as e:
    logger.critical(f"TensorFlow导入失败: {e}，请执行: pip install tensorflow")
    raise


def build_job_allocation_model(
    input_dim: int,
    n_classes: int,
    hidden_layers: List[int],
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
    random_state: int = 42
) -> Model:
    """
    构建岗位分配深度学习模型
    使用全连接神经网络进行多分类
    Args:
        input_dim: 输入特征维度
        n_classes: 输出类别数（岗位数）
        hidden_layers: 隐藏层神经元数量列表
        dropout_rate: Dropout比率
        learning_rate: 学习率
        random_state: 随机种子
    Returns:
        编译好的Keras Model
    """
    tf.random.set_seed(random_state)

    # 输入层
    inputs = keras.Input(shape=(input_dim,), name="employee_features")
    x = layers.BatchNormalization()(inputs)

    # 隐藏层（动态构建）
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(
            units=units,
            activation="relu",
            kernel_regularizer=l2(1e-4),
            name=f"dense_{i+1}"
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Dropout(rate=dropout_rate, name=f"dropout_{i+1}")(x)

    # 输出层（softmax多分类）
    outputs = layers.Dense(
        units=n_classes,
        activation="softmax",
        name="job_probability"
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="JobAllocationModel")

    # 编译模型
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    logger.info(f"模型构建完成:")
    logger.info(f"  输入维度: {input_dim}")
    logger.info(f"  隐藏层: {hidden_layers}")
    logger.info(f"  输出类别: {n_classes}")
    logger.info(f"  Dropout率: {dropout_rate}")
    logger.info(f"  学习率: {learning_rate}")
    model.summary(print_fn=logger.info)

    return model


def prepare_training_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = "job_label_numeric",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    准备训练和测试数据，包含标准化处理
    Args:
        df: 输入DataFrame
        feature_cols: 特征列名列表
        label_col: 标签列名
        test_size: 测试集比例
        random_state: 随机种子
    Returns:
        (X_train, X_test, y_train, y_test)
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        logger.error(f"scikit-learn导入失败: {e}，请执行: pip install scikit-learn")
        raise

    # 提取特征和标签
    X = df[feature_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int32)

    logger.info(f"原始数据 - X形状: {X.shape}, y形状: {y.shape}")
    logger.info(f"标签分布: {np.unique(y, return_counts=True)}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # 分层抽样，保持类别比例
    )

    # 标准化特征
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    logger.info(
        f"数据准备完成 - 训练集: {X_train.shape}, 测试集: {X_test.shape}"
    )

    return X_train, X_test, y_train, y_test


def train_model(
    model: Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 32,
    epochs: int = 100,
    early_stop_patience: int = 10,
    validation_split: float = 0.2,
    model_save_path: str = "file/models/job_allocation_model.keras",
    random_state: int = 42
) -> Dict:
    """
    训练岗位分配模型
    Args:
        model: 编译好的模型
        X_train: 训练特征
        X_test: 测试特征
        y_train: 训练标签
        y_test: 测试标签
        batch_size: 批次大小
        epochs: 最大训练轮数
        early_stop_patience: 早停耐心值
        validation_split: 验证集比例
        model_save_path: 模型保存路径
        random_state: 随机种子
    Returns:
        训练历史记录字典
    """
    tf.random.set_seed(random_state)

    # 回调函数
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=early_stop_patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        )
    ]

    logger.info("开始训练模型...")
    logger.info(
        f"训练参数: batch_size={batch_size}, epochs={epochs}, "
        f"patience={early_stop_patience}"
    )

    try:
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=2
        )

        # 评估测试集
        test_loss, test_accuracy = model.evaluate(
            X_test, y_test, verbose=0
        )
        logger.info(f"测试集评估 - Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.4f}")

        # 保存模型目录
        save_dir = os.path.dirname(model_save_path)
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        # 保存训练历史
        history_dict = {}
        for key in history.history:
            history_dict[key] = [float(v) for v in history.history[key]]
        history_dict["test_loss"] = float(test_loss)
        history_dict["test_accuracy"] = float(test_accuracy)

        history_path = model_save_path.replace(".keras", "_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history_dict, f, ensure_ascii=False, indent=2)

        logger.info(f"模型已保存到: {model_save_path}")
        logger.info(f"训练历史已保存到: {history_path}")

        return history_dict

    except Exception as e:
        logger.error(f"模型训练失败: {e}")
        raise


def evaluate_model_detailed(
    model: Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    results_path: str = "file/models/evaluation_results.json"
) -> Dict:
    """
    详细评估模型性能，包含分类报告和混淆矩阵
    Args:
        model: 训练好的模型
        X_test: 测试特征
        y_test: 测试标签
        class_names: 类别名称列表
        results_path: 评估结果保存路径
    Returns:
        评估结果字典（含 y_test 和 y_pred 用于可视化）
    """
    try:
        from sklearn.metrics import (
            classification_report,
            confusion_matrix,
            accuracy_score,
            precision_score,
            recall_score,
            f1_score
        )
    except ImportError:
        logger.error("scikit-learn导入失败")
        raise

    # 预测
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    # 计算各项指标
    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, average="weighted"))
    recall = float(recall_score(y_test, y_pred, average="weighted"))
    f1 = float(f1_score(y_test, y_pred, average="weighted"))

    # 获取测试集中实际出现的类别
    present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    present_class_names = [class_names[i] for i in present_labels]

    # 分类报告（仅包含测试集中实际出现的类别）
    report = classification_report(
        y_test, y_pred,
        labels=present_labels,
        target_names=present_class_names,
        output_dict=True,
        zero_division=0
    )

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    cm_list = cm.tolist()

    logger.info("=" * 60)
    logger.info("模型详细评估结果:")
    logger.info(f"  准确率 (Accuracy):  {accuracy:.4f}")
    logger.info(f"  精确率 (Precision): {precision:.4f}")
    logger.info(f"  召回率 (Recall):    {recall:.4f}")
    logger.info(f"  F1分数 (F1-Score):  {f1:.4f}")
    logger.info("=" * 60)

    results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "classification_report": report,
        "confusion_matrix": cm_list,
        "class_names": class_names,
        "n_test_samples": len(y_test),
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist()
    }

    # 保存评估结果
    save_dir = os.path.dirname(results_path)
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"评估结果已保存到: {results_path}")

    return results


def predict_job_allocation(
    model: Model,
    employee_features: np.ndarray,
    class_names: List[str],
    top_k: int = 3
) -> List[Dict]:
    """
    预测员工最适合的岗位
    Args:
        model: 训练好的模型
        employee_features: 员工特征数组 (n_samples, n_features)
        class_names: 岗位类别名称列表
        top_k: 返回前k个最匹配的岗位
    Returns:
        预测结果列表，每个元素包含top_k岗位及概率
    """
    try:
        predictions = model.predict(employee_features, verbose=0)
        results = []

        for i, proba in enumerate(predictions):
            # 获取top_k索引
            top_indices = np.argsort(proba)[::-1][:top_k]
            top_jobs = []
            for idx in top_indices:
                top_jobs.append({
                    "job_name": class_names[idx],
                    "probability": round(float(proba[idx]), 4)
                })
            results.append({
                "employee_index": i,
                "top_matches": top_jobs,
                "best_match": class_names[int(np.argmax(proba))],
                "confidence": round(float(np.max(proba)), 4)
            })

        logger.info(f"预测完成，共{len(results)}个样本")
        return results

    except Exception as e:
        logger.error(f"预测失败: {e}")
        raise


def load_trained_model(model_path: str) -> Optional[Model]:
    """
    加载已训练的模型
    Args:
        model_path: 模型文件路径
    Returns:
        加载的模型，失败返回None
    """
    try:
        if not os.path.exists(model_path):
            logger.warning(f"模型文件不存在: {model_path}")
            return None
        model = keras.models.load_model(model_path)
        logger.info(f"模型加载成功: {model_path}")
        return model
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        return None


def plot_training_curves(
    history_dict: Dict,
    save_path: str = "file/models/training_curve.png",
    dpi: int = 150
) -> bool:
    """
    绘制训练/验证 Loss 和 Accuracy 曲线
    Args:
        history_dict: 训练历史字典，需包含 loss/val_loss/accuracy/val_accuracy 键
        save_path: 图片保存路径
        dpi: 图片分辨率
    Returns:
        是否保存成功
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # 非交互式后端，避免GUI依赖
        import matplotlib.pyplot as plt

        # 设置中文字体支持
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        epochs = range(1, len(history_dict.get("loss", [])) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 子图1: Loss 曲线
        ax1 = axes[0]
        ax1.plot(epochs, history_dict.get("loss", []), "b-", linewidth=2,
                 label="训练 Loss", marker="o", markersize=3)
        ax1.plot(epochs, history_dict.get("val_loss", []), "r--", linewidth=2,
                 label="验证 Loss", marker="s", markersize=3)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title("训练与验证 Loss 曲线", fontsize=14, fontweight="bold")
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        # 标注最佳epoch
        if history_dict.get("val_loss"):
            best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
            best_val = float(np.min(history_dict["val_loss"]))
            ax1.axvline(x=best_epoch, color="gray", linestyle=":", alpha=0.7)
            ax1.annotate(f"最优 Epoch: {best_epoch}\nVal Loss: {best_val:.4f}",
                         xy=(best_epoch, best_val),
                         xytext=(best_epoch + 2, best_val + 0.1),
                         fontsize=9, color="gray",
                         arrowprops=dict(arrowstyle="->", color="gray", alpha=0.7))

        # 子图2: Accuracy 曲线
        ax2 = axes[1]
        ax2.plot(epochs, history_dict.get("accuracy", []), "b-", linewidth=2,
                 label="训练 Accuracy", marker="o", markersize=3)
        ax2.plot(epochs, history_dict.get("val_accuracy", []), "r--", linewidth=2,
                 label="验证 Accuracy", marker="s", markersize=3)
        # 测试集准确率水平线
        if "test_accuracy" in history_dict:
            ax2.axhline(y=history_dict["test_accuracy"], color="green",
                        linestyle="-.", linewidth=1.5, alpha=0.7,
                        label=f"测试 Accuracy: {history_dict['test_accuracy']:.4f}")
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy", fontsize=12)
        ax2.set_title("训练与验证 Accuracy 曲线", fontsize=14, fontweight="bold")
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        # 标注最佳epoch
        if history_dict.get("val_accuracy"):
            best_epoch = int(np.argmax(history_dict["val_accuracy"])) + 1
            best_val = float(np.max(history_dict["val_accuracy"]))
            ax2.axvline(x=best_epoch, color="gray", linestyle=":", alpha=0.7)
            ax2.annotate(f"最优 Epoch: {best_epoch}\nVal Acc: {best_val:.4f}",
                         xy=(best_epoch, best_val),
                         xytext=(best_epoch + 2, best_val - 0.05),
                         fontsize=9, color="gray",
                         arrowprops=dict(arrowstyle="->", color="gray", alpha=0.7))

        fig.suptitle("岗位分配模型 - 训练曲线", fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()

        # 保存图片
        save_dir = os.path.dirname(save_path)
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"训练曲线图已保存到: {save_path}")
        return True

    except ImportError:
        logger.error("matplotlib未安装，无法绘制训练曲线，请执行: pip install matplotlib")
        return False
    except Exception as e:
        logger.error(f"绘制训练曲线失败: {e}")
        return False


def plot_confusion_matrix_heatmap(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str = "file/models/confusion_matrix.png",
    normalize: bool = True,
    dpi: int = 150
) -> bool:
    """
    绘制混淆矩阵热力图
    Args:
        y_test: 真实标签数组
        y_pred: 预测标签数组
        class_names: 类别名称列表
        save_path: 图片保存路径
        normalize: 是否归一化为百分比显示
        dpi: 图片分辨率
    Returns:
        是否保存成功
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        import seaborn as sns

        # 设置中文字体支持
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        # 获取测试集中实际出现的类别索引
        present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
        present_names = [class_names[i] for i in present_labels]
        n_classes = len(present_labels)

        # 按实际出现的标签计算混淆矩阵（确保维度一致）
        cm = confusion_matrix(y_test, y_pred, labels=present_labels)
        cm_present = cm

        # 是否归一化
        if normalize and cm_present.sum(axis=1).any():
            cm_display = cm_present.astype("float") / cm_present.sum(axis=1)[:, np.newaxis]
            cm_display = np.nan_to_num(cm_display, nan=0.0)
            fmt = ".1%"
            vmax = 1.0
        else:
            cm_display = cm_present
            fmt = "d"
            vmax = None

        # 计算图片大小（类别多时自适应）
        fig_size = max(8, n_classes * 0.9)
        fig, ax = plt.subplots(figsize=(fig_size + 1.5, fig_size))

        # 绘制热力图
        sns.heatmap(
            cm_display,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=present_names,
            yticklabels=present_names,
            ax=ax,
            vmin=0,
            vmax=vmax,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "比例" if normalize else "数量"}
        )

        ax.set_xlabel("预测岗位", fontsize=13, fontweight="bold")
        ax.set_ylabel("真实岗位", fontsize=13, fontweight="bold")
        ax.set_title("岗位分配模型 - 混淆矩阵", fontsize=15, fontweight="bold", pad=15)

        # 旋转标签避免重叠
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=10)

        plt.tight_layout()

        # 保存图片
        save_dir = os.path.dirname(save_path)
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"混淆矩阵图已保存到: {save_path}")
        return True

    except ImportError as e:
        logger.error(f"依赖缺失，无法绘制混淆矩阵: {e}，请执行: pip install matplotlib seaborn")
        return False
    except Exception as e:
        logger.error(f"绘制混淆矩阵失败: {e}")
        return False