"""配置管理模块 - 使用 pydantic-settings 集中管理所有配置"""
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置类，支持环境变量覆盖"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API 配置
    dashscope_api_key: str = ""

    # 模型配置
    model_name: str = "qwen-plus"
    embedding_model: str = "text-embedding-v2"
    temperature: float = 0.1

    # 文档处理配置
    chunk_size: int = 500
    chunk_overlap: int = 50

    # 检索配置
    top_k: int = 3
    score_threshold: float = 1.0
    hybrid_search_enabled: bool = True
    bm25_weight: float = 0.3
    vector_weight: float = 0.7

    # 缓存配置
    cache_enabled: bool = True
    cache_ttl: int = 3600
    cache_max_size: int = 1000

    # 日志配置
    log_level: str = "INFO"
    log_file: Optional[str] = "logs/app.log"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # 监控配置
    langsmith_enabled: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "faq-agent"

    # 存储配置
    persist_directory: str = "vectorstore"

    # 安全配置
    max_expression_length: int = 100
    max_query_length: int = 1000


# 全局配置实例
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取配置单例"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """重新加载配置"""
    global _settings
    _settings = Settings()
    return _settings
