"""
Gemini API 定价配置和费用计算工具。

价格单位：美元/百万 tokens
"""

from typing import Dict, Optional

# 模型定价配置
# 格式: {model_version: {input_price, output_price}}
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-3-flash-preview": {
        "input_price": 0.25,   # 每百万输入 tokens
        "output_price": 1.5    # 每百万输出 tokens
    },
    "gemini-2.5-flash-lite": {
        "input_price": 0.05,   # 每百万输入 tokens
        "output_price": 0.2    # 每百万输出 tokens
    },
    "gemini-3.1-flash-lite-preview": {
        "input_price": 0.125,    # 每百万输入 tokens
        "output_price": 0.75    # 每百万输出 tokens
    }
}


def get_model_pricing(model_version: str) -> Optional[Dict[str, float]]:
    """
    获取指定模型的定价信息。
    
    Args:
        model_version: 模型版本名称
        
    Returns:
        定价配置字典，如果模型未找到则返回 None
    """
    # 尝试精确匹配
    if model_version in MODEL_PRICING:
        return MODEL_PRICING[model_version]
    
    # 尝试前缀匹配（处理版本号变化）
    for known_model, pricing in MODEL_PRICING.items():
        if model_version.startswith(known_model) or known_model in model_version:
            return pricing
    
    return None


def calculate_cost(input_tokens: int, output_tokens: int, model_version: str) -> Optional[float]:
    """
    计算 API 调用费用。
    
    Args:
        input_tokens: 输入 token 数量
        output_tokens: 输出 token 数量
        model_version: 模型版本名称
        
    Returns:
        费用（美元），如果无法计算则返回 None
    """
    pricing = get_model_pricing(model_version)
    if pricing is None:
        return None
    
    input_cost = (input_tokens / 1_000_000) * pricing["input_price"]
    output_cost = (output_tokens / 1_000_000) * pricing["output_price"]
    
    return round(input_cost + output_cost, 6)


def format_cost(cost_usd: Optional[float]) -> str:
    """
    格式化费用显示。
    
    Args:
        cost_usd: 美元金额
        
    Returns:
        格式化后的字符串
    """
    if cost_usd is None:
        return "N/A"
    if cost_usd < 0.000001:
        return f"${cost_usd:.8f}"
    return f"${cost_usd:.6f}"
