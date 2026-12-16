"""
日志配置模块 - 统一管理项目日志输出
提供分级日志功能，替代全局print输出
"""
import logging
import os
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(
    log_name: str = "job_allocation",
    log_dir: str = "file/logs",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG
) -> logging.Logger:
    """
    配置并返回日志记录器，支持控制台和文件双输出
    Args:
        log_name: 日志记录器名称
        log_dir: 日志文件存储目录
        console_level: 控制台输出级别
        file_level: 文件输出级别
    Returns:
        配置完成的Logger实例
    """
    try:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        logger = logging.getLogger(log_name)
        # 避免重复添加handler
        if logger.handlers:
            logger.handlers.clear()

        logger.setLevel(logging.DEBUG)

        # 日志格式：时间 - 名称 - 级别 - 消息
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 文件处理器（按日期命名）
        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_path / f"{log_name}_{date_str}.log"
        file_handler = logging.FileHandler(
            str(log_file), encoding="utf-8"
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"日志系统初始化完成，日志文件: {log_file}")
        return logger

    except Exception as e:
        # 降级方案：如果文件日志初始化失败，仅使用控制台
        fallback_logger = logging.getLogger(log_name)
        fallback_logger.setLevel(logging.INFO)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        fallback_logger.addHandler(console_handler)
        fallback_logger.warning(f"日志文件初始化失败: {e}，降级为仅控制台输出")
        return fallback_logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    获取指定名称的日志记录器，若不存在则创建
    Args:
        name: 日志记录器名称，默认使用根logger
    Returns:
        Logger实例
    """
    if name is None:
        name = "job_allocation"
    return logging.getLogger(name)