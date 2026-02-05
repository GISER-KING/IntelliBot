"""日志模块 - 统一日志配置"""
import logging
import os
import sys
from typing import Optional

from config import get_settings


def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """
    配置并返回 logger 实例

    Args:
        name: logger 名称
        log_file: 可选的日志文件路径，默认使用配置中的路径

    Returns:
        配置好的 logger 实例
    """
    settings = get_settings()

    logger = logging.getLogger(name)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    formatter = logging.Formatter(settings.log_format)

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler
    file_path = log_file or settings.log_file
    if file_path:
        log_dir = os.path.dirname(file_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# 预配置的 logger
def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 logger"""
    return setup_logger(name)
