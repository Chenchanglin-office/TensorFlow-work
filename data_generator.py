"""
数据生成模块 - 生成模拟的互联网公司员工岗位分配数据
包含员工特征生成和岗位标签生成，用于模型训练
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import os

# 延迟导入logger，避免循环依赖
import logging
logger = logging.getLogger("job_allocation")


def load_config(config_path: str = "file/config.json") -> dict:
    """
    加载配置文件
    Args:
        config_path: 配置文件路径
    Returns:
        配置字典
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        logger.info(f"配置文件加载成功: {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"配置文件未找到: {config_path}，使用默认配置")
        # 降级方案：返回默认配置
        return {
            "random_state": 42,
            "data": {
                "total_samples": 2000,
                "job_categories": [
                    "前端开发工程师", "后端开发工程师", "数据分析师",
                    "算法工程师", "产品经理", "UI/UX设计师",
                    "测试工程师", "运维工程师", "安全工程师", "项目经理"
                ],
                "skills_list": [
                    "Python", "Java", "JavaScript", "C++", "Go", "Rust",
                    "SQL", "Spark", "Hadoop", "TensorFlow", "PyTorch",
                    "React", "Vue", "Angular", "Django", "Spring",
                    "Docker", "Kubernetes", "Linux", "Git", "Figma",
                    "Tableau", "Excel", "Scrum", "Agile"
                ],
                "education_levels": ["专科", "本科", "硕士", "博士"]
            }
        }
    except Exception as e:
        logger.error(f"配置文件加载异常: {e}，使用默认配置")
        return {
            "random_state": 42,
            "data": {
                "total_samples": 2000,
                "job_categories": [
                    "前端开发工程师", "后端开发工程师", "数据分析师",
                    "算法工程师", "产品经理", "UI/UX设计师",
                    "测试工程师", "运维工程师", "安全工程师", "项目经理"
                ],
                "skills_list": [
                    "Python", "Java", "JavaScript", "C++", "Go",
                    "SQL", "React", "Docker", "Linux", "Git"
                ],
                "education_levels": ["专科", "本科", "硕士", "博士"]
            }
        }


def set_global_seed(random_state: int) -> None:
    """
    设置全局随机种子，确保实验可复现
    Args:
        random_state: 随机种子值
    """
    import random
    random.seed(random_state)
    np.random.seed(random_state)
    try:
        import tensorflow as tf
        tf.random.set_seed(random_state)
        logger.info(f"全局随机种子已设置为: {random_state}")
    except ImportError:
        logger.warning("TensorFlow未安装，跳过TF随机种子设置")


def generate_employee_features(
    n_samples: int,
    skills_list: List[str],
    education_levels: List[str],
    random_state: int
) -> pd.DataFrame:
    """
    生成员工特征数据，模拟真实员工属性
    Args:
        n_samples: 生成样本数量
        skills_list: 技能列表
        education_levels: 学历等级列表
        random_state: 随机种子
    Returns:
        包含员工特征的DataFrame
    """
    np.random.seed(random_state)

    n_skills = len(skills_list)
    data: Dict[str, list] = {
        "employee_id": [],
        "age": [],
        "work_years": [],
        "education": [],
        "education_numeric": [],
        "skill_score": [],
        "expected_salary": [],
        "communication_score": [],
        "teamwork_score": [],
        "leadership_score": [],
        "project_count": [],
        "certification_count": [],
        "city_preference": [],
    }
    # 为每个技能生成独立列
    for skill in skills_list:
        data[f"skill_{skill}"] = []

    cities = ["北京", "上海", "深圳", "杭州", "广州", "成都", "武汉", "南京"]

    for i in range(n_samples):
        data["employee_id"].append(f"EMP{i+1:05d}")
        # 年龄：22-45岁
        age = np.random.randint(22, 46)
        data["age"].append(age)
        # 工作年限：年龄-18 到 年龄-22
        work_years = max(0, age - np.random.randint(18, 23))
        work_years = min(work_years, np.random.randint(0, min(work_years + 1, 20)))
        data["work_years"].append(work_years)
        # 学历
        edu_idx = _sample_education(work_years, age, education_levels)
        data["education"].append(education_levels[edu_idx])
        data["education_numeric"].append(edu_idx + 1)
        # 技能评分（0-100），基于技能列表生成
        base_skill = np.random.normal(60, 20)
        skill_scores = []
        for s_idx in range(n_skills):
            score = np.clip(
                int(base_skill + np.random.normal(0, 15)),
                0, 100
            )
            data[f"skill_{skills_list[s_idx]}"].append(score)
            skill_scores.append(score)
        data["skill_score"].append(int(np.mean(skill_scores)))
        # 期望薪资（万/年）：基于工作年限和学历
        base_salary = 8 + work_years * 3 + edu_idx * 2
        expected_salary = max(5, base_salary + np.random.normal(0, 3))
        data["expected_salary"].append(round(expected_salary, 1))
        # 沟通能力评分（0-100）
        data["communication_score"].append(
            int(np.clip(np.random.normal(65, 18), 0, 100))
        )
        # 团队协作评分（0-100）
        data["teamwork_score"].append(
            int(np.clip(np.random.normal(68, 16), 0, 100))
        )
        # 领导力评分（0-100）
        data["leadership_score"].append(
            int(np.clip(np.random.normal(50, 22), 0, 100))
        )
        # 项目经验数量
        data["project_count"].append(max(0, int(np.random.normal(work_years * 1.5, 2))))
        # 证书数量
        data["certification_count"].append(
            max(0, int(np.random.normal(edu_idx + 1, 1.5)))
        )
        # 城市偏好
        data["city_preference"].append(np.random.choice(cities))

    df = pd.DataFrame(data)
    logger.info(f"员工特征数据生成完成，样本数: {n_samples}，特征数: {len(df.columns)}")
    return df


def _sample_education(work_years: int, age: int, education_levels: List[str]) -> int:
    """
    根据年龄和工作年限合理采样学历
    Args:
        work_years: 工作年限
        age: 年龄
        education_levels: 学历列表
    Returns:
        学历索引
    """
    if age < 25:
        return np.random.choice([0, 1], p=[0.3, 0.7])  # 专科或本科
    elif age < 30:
        return np.random.choice([0, 1, 2], p=[0.15, 0.55, 0.3])
    else:
        return np.random.choice([0, 1, 2, 3], p=[0.1, 0.4, 0.35, 0.15])


def assign_job_labels(
    df: pd.DataFrame,
    job_categories: List[str],
    skills_list: List[str],
    random_state: int
) -> pd.DataFrame:
    """
    根据员工特征自动生成岗位标签（多分类标签）
    使用规则 + 噪声 模拟真实的岗位分配逻辑
    Args:
        df: 员工特征DataFrame
        job_categories: 岗位类别列表
        skills_list: 技能列表
        random_state: 随机种子
    Returns:
        添加了岗位标签的DataFrame
    """
    np.random.seed(random_state)
    n_jobs = len(job_categories)
    df_copy = df.copy()

    # 定义每个岗位的核心技能权重（技能索引对应技能列表）
    job_skill_weights: Dict[str, Dict[str, float]] = {
        "前端开发工程师": {"JavaScript": 0.9, "React": 0.7, "Vue": 0.7, "Angular": 0.5, "Git": 0.4},
        "后端开发工程师": {"Python": 0.5, "Java": 0.8, "Go": 0.5, "Rust": 0.4, "Django": 0.4, "Spring": 0.7, "SQL": 0.6, "Docker": 0.5},
        "数据分析师": {"Python": 0.6, "SQL": 0.8, "Spark": 0.5, "Hadoop": 0.4, "Tableau": 0.5, "Excel": 0.7},
        "算法工程师": {"Python": 0.8, "TensorFlow": 0.8, "PyTorch": 0.8, "C++": 0.5, "SQL": 0.4},
        "产品经理": {"Scrum": 0.7, "Agile": 0.7, "Excel": 0.5, "Figma": 0.4},
        "UI/UX设计师": {"Figma": 0.9, "JavaScript": 0.3, "React": 0.3},
        "测试工程师": {"Python": 0.5, "Java": 0.4, "SQL": 0.3, "Git": 0.5, "Docker": 0.3},
        "运维工程师": {"Linux": 0.9, "Docker": 0.8, "Kubernetes": 0.8, "Python": 0.4, "SQL": 0.3},
        "安全工程师": {"Python": 0.6, "C++": 0.5, "Linux": 0.7, "Go": 0.4},
        "项目经理": {"Scrum": 0.8, "Agile": 0.8, "Git": 0.3, "Excel": 0.4}
    }

    labels = []
    label_scores = []

    for idx, row in df_copy.iterrows():
        scores = np.zeros(n_jobs)
        for j_idx, job in enumerate(job_categories):
            score = 0.0
            weights = job_skill_weights.get(job, {})
            # 技能匹配得分
            for skill, weight in weights.items():
                if skill in skills_list:
                    skill_col = f"skill_{skill}"
                    score += row[skill_col] * weight
            # 工作年限调整
            if job in ["项目经理", "产品经理"]:
                score += min(row["work_years"], 10) * 2
            elif job in ["算法工程师", "安全工程师"]:
                score += row["education_numeric"] * 5
            elif job in ["前端开发工程师", "UI/UX设计师"]:
                score += (100 - abs(row["age"] - 28)) * 0.3
            # 软技能调整
            if job in ["产品经理", "项目经理"]:
                score += row["communication_score"] * 0.5 + row["leadership_score"] * 0.5
            if job in ["测试工程师"]:
                score += row["teamwork_score"] * 0.4
            scores[j_idx] = score

        # 添加噪声模拟真实不确定性
        noise = np.random.normal(0, 5, n_jobs)
        scores = scores + noise
        # 选择得分最高的岗位
        best_job_idx = int(np.argmax(scores))
        labels.append(job_categories[best_job_idx])
        label_scores.append(scores[best_job_idx])

    df_copy["job_label"] = labels
    df_copy["job_label_numeric"] = [job_categories.index(l) for l in labels]
    df_copy["match_score"] = label_scores

    # 统计各类别分布
    class_dist = df_copy["job_label"].value_counts()
    logger.info(f"岗位标签生成完成，类别分布:\n{class_dist.to_string()}")
    return df_copy


def load_or_generate_data(
    config: dict,
    data_path: str = "file/data/job_allocation_data.csv",
    force_regenerate: bool = False
) -> pd.DataFrame:
    """
    加载已有数据或生成新数据（带降级方案）
    Args:
        config: 配置字典
        data_path: 数据文件路径
        force_regenerate: 是否强制重新生成
    Returns:
        完整的员工岗位数据DataFrame
    """
    data_cfg = config.get("data", {})
    random_state = config.get("random_state", 42)

    # 尝试从缓存文件加载
    if not force_regenerate and os.path.exists(data_path):
        try:
            df = pd.read_csv(data_path, encoding="utf-8")
            logger.info(f"从缓存加载数据成功: {data_path}，共{len(df)}条记录")
            return df
        except Exception as e:
            logger.warning(f"缓存数据加载失败: {e}，将重新生成数据")

    # 生成数据
    try:
        total_samples = data_cfg.get("total_samples", 2000)
        skills_list = data_cfg.get("skills_list", [])
        education_levels = data_cfg.get("education_levels", [])
        job_categories = data_cfg.get("job_categories", [])

        logger.info("开始生成员工特征数据...")
        df = generate_employee_features(
            n_samples=total_samples,
            skills_list=skills_list,
            education_levels=education_levels,
            random_state=random_state
        )

        logger.info("开始生成岗位标签...")
        df = assign_job_labels(
            df=df,
            job_categories=job_categories,
            skills_list=skills_list,
            random_state=random_state
        )

        # 保存到文件
        save_dir = os.path.dirname(data_path)
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False, encoding="utf-8")
        logger.info(f"数据已保存到: {data_path}")

        return df

    except Exception as e:
        logger.error(f"数据生成失败: {e}")
        # 降级方案：生成小规模简单数据
        logger.warning("启用降级方案，生成最小规模数据")
        small_cfg = config.copy()
        small_cfg["data"] = {
            "total_samples": 100,
            "job_categories": ["前端开发工程师", "后端开发工程师", "数据分析师"],
            "skills_list": ["Python", "Java", "JavaScript", "SQL", "Git"],
            "education_levels": ["本科", "硕士"]
        }
        return load_or_generate_data(small_cfg, data_path, force_regenerate=True)


def get_feature_columns(df: pd.DataFrame, skills_list: List[str]) -> List[str]:
    """
    提取用于模型训练的特征列名
    Args:
        df: 数据DataFrame
        skills_list: 技能列表
    Returns:
        特征列名列表
    """
    feature_cols = [
        "age", "work_years", "education_numeric",
        "skill_score", "expected_salary",
        "communication_score", "teamwork_score",
        "leadership_score", "project_count", "certification_count"
    ]
    # 添加技能特征列
    for skill in skills_list:
        col_name = f"skill_{skill}"
        if col_name in df.columns:
            feature_cols.append(col_name)
    return feature_cols


if __name__ == "__main__":
    # 测试数据生成
    from logger_config import setup_logger
    setup_logger()
    config = load_config()
    set_global_seed(config["random_state"])
    df = load_or_generate_data(config, force_regenerate=True)
    print(f"数据形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
    print(df.head())