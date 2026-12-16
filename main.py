"""
主入口模块 - 基于TensorFlow的互联网公司岗位分配模型
整合数据生成、模型训练、评估和预测的完整流程
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import logging

# 将当前目录加入路径，便于模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from logger_config import setup_logger, get_logger
from data_generator import (
    load_config,
    set_global_seed,
    load_or_generate_data,
    get_feature_columns,
)
from data_collector import (
    collect_job_market_data,
    save_collected_data,
)
from model import (
    build_job_allocation_model,
    prepare_training_data,
    train_model,
    evaluate_model_detailed,
    predict_job_allocation,
    load_trained_model,
    plot_training_curves,
    plot_confusion_matrix_heatmap,
)

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent


def initialize_project(
    config_path: str = "file/config.json"
) -> Tuple[dict, logging.Logger]:
    """
    项目初始化：加载配置、设置日志和随机种子
    Args:
        config_path: 配置文件路径
    Returns:
        (配置字典, 日志记录器)
    """
    # 初始化日志系统
    logger = setup_logger(
        log_name="job_allocation",
        log_dir="file/logs"
    )
    logger.info("=" * 60)
    logger.info("基于TensorFlow的互联网公司岗位分配模型 - 项目启动")
    logger.info("=" * 60)

    # 加载配置
    config = load_config(config_path)

    # 设置全局随机种子
    random_state = config.get("random_state", 42)
    set_global_seed(random_state)
    logger.info(f"随机种子(来自配置文件): {random_state}")

    return config, logger


def run_data_collection(config: dict, logger: logging.Logger) -> Dict:
    """
    执行数据采集流程
    Args:
        config: 配置字典
        logger: 日志记录器
    Returns:
        采集的岗位市场数据
    """
    logger.info("-" * 40)
    logger.info("阶段1: 数据采集")
    logger.info("-" * 40)

    data_dir = config.get("paths", {}).get("data_dir", "file/data")
    collected_path = os.path.join(data_dir, "collected_job_market.json")

    # 采集岗位市场数据（带三级降级方案）
    market_data = collect_job_market_data(
        api_url=None,  # 可替换为真实公开API
        local_path=collected_path
    )
    save_collected_data(market_data, collected_path)

    job_count = len(market_data.get("job_descriptions", []))
    logger.info(f"数据采集完成，共获取 {job_count} 个岗位描述")

    return market_data


def run_data_preparation(
    config: dict,
    logger: logging.Logger
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    执行数据准备流程（生成或加载训练数据）
    Args:
        config: 配置字典
        logger: 日志记录器
    Returns:
        (DataFrame, 特征列列表, 岗位类别列表)
    """
    logger.info("-" * 40)
    logger.info("阶段2: 数据准备")
    logger.info("-" * 40)

    data_dir = config.get("paths", {}).get("data_dir", "file/data")
    data_path = os.path.join(data_dir, "job_allocation_data.csv")

    # 加载或生成训练数据
    df = load_or_generate_data(config, data_path, force_regenerate=False)

    # 获取特征列和类别
    skills_list = config.get("data", {}).get("skills_list", [])
    job_categories = config.get("data", {}).get("job_categories", [])

    feature_cols = get_feature_columns(df, skills_list)
    logger.info(f"特征列数量: {len(feature_cols)}")
    logger.info(f"岗位类别数量: {len(job_categories)}")
    logger.info(f"数据样本总数: {len(df)}")

    return df, feature_cols, job_categories


def run_model_training(
    config: dict,
    df: pd.DataFrame,
    feature_cols: List[str],
    job_categories: List[str],
    logger: logging.Logger
) -> tuple:
    """
    执行模型训练流程
    Args:
        config: 配置字典
        df: 训练数据
        feature_cols: 特征列
        job_categories: 岗位类别
        logger: 日志记录器
    Returns:
        (训练好的模型, 测试数据元组)
    """
    logger.info("-" * 40)
    logger.info("阶段3: 模型训练")
    logger.info("-" * 40)

    model_cfg = config.get("model", {})
    random_state = config.get("random_state", 42)
    model_dir = config.get("paths", {}).get("model_dir", "file/models")
    model_path = os.path.join(model_dir, "job_allocation_model.keras")

    # 准备训练数据
    X_train, X_test, y_train, y_test = prepare_training_data(
        df=df,
        feature_cols=feature_cols,
        label_col="job_label_numeric",
        test_size=model_cfg.get("validation_split", 0.2),
        random_state=random_state
    )

    # 构建模型
    model = build_job_allocation_model(
        input_dim=len(feature_cols),
        n_classes=len(job_categories),
        hidden_layers=model_cfg.get("hidden_layers", [128, 64, 32]),
        dropout_rate=model_cfg.get("dropout_rate", 0.3),
        learning_rate=model_cfg.get("learning_rate", 0.001),
        random_state=random_state
    )

    # 训练模型
    history_dict = train_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        batch_size=model_cfg.get("batch_size", 32),
        epochs=model_cfg.get("epochs", 100),
        early_stop_patience=model_cfg.get("early_stop_patience", 10),
        validation_split=model_cfg.get("validation_split", 0.2),
        model_save_path=model_path,
        random_state=random_state
    )

    return model, (X_train, X_test, y_train, y_test), history_dict


def run_model_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    job_categories: List[str],
    config: dict,
    logger: logging.Logger
) -> Dict:
    """
    执行模型评估流程
    Args:
        model: 训练好的模型
        X_test: 测试特征
        y_test: 测试标签
        job_categories: 岗位类别
        config: 配置字典
        logger: 日志记录器
    Returns:
        评估结果字典
    """
    logger.info("-" * 40)
    logger.info("阶段4: 模型评估")
    logger.info("-" * 40)

    model_dir = config.get("paths", {}).get("model_dir", "file/models")
    results_path = os.path.join(model_dir, "evaluation_results.json")

    eval_results = evaluate_model_detailed(
        model=model,
        X_test=X_test,
        y_test=y_test,
        class_names=job_categories,
        results_path=results_path
    )

    return eval_results


def run_visualization(
    history_dict: Dict,
    eval_results: Dict,
    job_categories: List[str],
    config: dict,
    logger: logging.Logger
) -> None:
    """
    执行可视化流程：绘制训练曲线和混淆矩阵
    Args:
        history_dict: 训练历史字典
        eval_results: 评估结果字典（含 y_test, y_pred）
        job_categories: 岗位类别名称列表
        config: 配置字典
        logger: 日志记录器
    """
    logger.info("-" * 40)
    logger.info("阶段5: 可视化图表生成")
    logger.info("-" * 40)

    model_dir = config.get("paths", {}).get("model_dir", "file/models")

    # 绘制训练/验证 Loss 和 Accuracy 曲线
    training_curve_path = os.path.join(model_dir, "training_curve.png")
    logger.info("正在生成训练曲线图...")
    plot_training_curves(
        history_dict=history_dict,
        save_path=training_curve_path
    )

    # 绘制混淆矩阵
    confusion_matrix_path = os.path.join(model_dir, "confusion_matrix.png")
    logger.info("正在生成混淆矩阵图...")
    y_test_array = np.array(eval_results.get("y_test", []), dtype=np.int32)
    y_pred_array = np.array(eval_results.get("y_pred", []), dtype=np.int32)

    if len(y_test_array) > 0 and len(y_pred_array) > 0:
        plot_confusion_matrix_heatmap(
            y_test=y_test_array,
            y_pred=y_pred_array,
            class_names=job_categories,
            save_path=confusion_matrix_path
        )
    else:
        logger.warning("评估结果中缺少预测数据，跳过混淆矩阵绘制")


def run_prediction_demo(
    model,
    df: pd.DataFrame,
    feature_cols: List[str],
    job_categories: List[str],
    logger: logging.Logger,
    n_samples: int = 5
) -> None:
    """
    执行预测演示
    Args:
        model: 训练好的模型
        df: 原始数据
        feature_cols: 特征列
        job_categories: 岗位类别
        logger: 日志记录器
        n_samples: 演示样本数
    """
    logger.info("-" * 40)
    logger.info("阶段5: 预测演示")
    logger.info("-" * 40)

    # 选取几个样本进行预测演示
    try:
        from sklearn.preprocessing import StandardScaler
        X_all = df[feature_cols].values.astype(np.float32)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_all).astype(np.float32)

        sample_indices = np.random.choice(len(df), min(n_samples, len(df)), replace=False)
        sample_features = X_scaled[sample_indices]

        predictions = predict_job_allocation(
            model=model,
            employee_features=sample_features,
            class_names=job_categories,
            top_k=3
        )

        for pred in predictions:
            idx = sample_indices[pred["employee_index"]]
            actual_job = df.iloc[idx]["job_label"]
            logger.info(
                f"员工 {df.iloc[idx]['employee_id']}: "
                f"实际岗位={actual_job}, "
                f"预测最佳岗位={pred['best_match']}, "
                f"置信度={pred['confidence']:.2%}"
            )
            for rank, match in enumerate(pred["top_matches"], 1):
                logger.info(f"  Top{rank}: {match['job_name']} ({match['probability']:.2%})")

        # 计算演示准确率
        correct = 0
        for pred in predictions:
            idx = sample_indices[pred["employee_index"]]
            if pred["best_match"] == df.iloc[idx]["job_label"]:
                correct += 1
        logger.info(f"演示样本准确率: {correct}/{n_samples} = {correct/n_samples:.2%}")

    except Exception as e:
        logger.error(f"预测演示失败: {e}")


def main() -> None:
    """主函数 - 执行完整的岗位分配模型流程"""
    start_time = time.time()

    try:
        # 初始化项目
        config, logger = initialize_project()

        # 阶段1: 数据采集
        run_data_collection(config, logger)

        # 阶段2: 数据准备
        df, feature_cols, job_categories = run_data_preparation(
            config, logger
        )

        # 阶段3: 模型训练
        model, (X_train, X_test, y_train, y_test), history_dict = run_model_training(
            config, df, feature_cols, job_categories, logger
        )

        # 阶段4: 模型评估
        eval_results = run_model_evaluation(
            model, X_test, y_test, job_categories, config, logger
        )

        # 阶段5: 可视化图表生成
        run_visualization(
            history_dict, eval_results, job_categories, config, logger
        )

        # 阶段6: 预测演示
        run_prediction_demo(
            model, df, feature_cols, job_categories, logger, n_samples=5
        )

        # 输出最终结果摘要
        elapsed_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("项目执行完成!")
        logger.info(f"总耗时: {elapsed_time:.2f} 秒")
        logger.info(f"模型准确率: {eval_results['accuracy']:.4f}")
        logger.info(f"模型F1分数: {eval_results['f1_score']:.4f}")
        logger.info("=" * 60)

        # 输出学号 - 按规范要求
        student_id = config.get("output", {}).get("student_id", "23053080615")
        print(f"\n{'*' * 40}")
        print(f"*  学号: {student_id}  *")
        print(f"{'*' * 40}\n")

    except KeyboardInterrupt:
        logger.warning("用户中断执行")
        student_id = "23053080615"
        print(f"\n{'*' * 40}")
        print(f"*  学号: {student_id}  *")
        print(f"{'*' * 40}\n")
    except Exception as e:
        logger.critical(f"程序执行出错: {e}", exc_info=True)
        student_id = "23053080615"
        print(f"\n{'*' * 40}")
        print(f"*  学号: {student_id}  *")
        print(f"{'*' * 40}\n")
        raise


if __name__ == "__main__":
    main()