# ============================================
# 使用 Python 调用 AI API 发送提示词
# 这个示例展示如何结构化你的提示词
# ============================================

import json
from typing import Dict, Optional


class PromptBuilder:
    """提示词构建器，帮助你结构化地组织提示词"""

    def __init__(self):
        self.role = None          # 角色设定
        self.task = None          # 任务描述
        self.context = None       # 背景信息
        self.format = None        # 输出格式
        self.examples = []        # 示例
        self.constraints = []     # 约束条件

    def set_role(self, role: str) -> "PromptBuilder":
        """设定 AI 的角色"""
        self.role = role
        return self

    def set_task(self, task: str) -> "PromptBuilder":
        """设定任务"""
        self.task = task
        return self

    def set_context(self, context: str) -> "PromptBuilder":
        """设定背景信息"""
        self.context = context
        return self

    def set_format(self, format_spec: str) -> "PromptBuilder":
        """设定输出格式"""
        self.format = format_spec
        return self

    def add_example(self, input_example: str, output_example: str) -> "PromptBuilder":
        """添加示例"""
        self.examples.append({"input": input_example, "output": output_example})
        return self

    def add_constraint(self, constraint: str) -> "PromptBuilder":
        """添加约束条件"""
        self.constraints.append(constraint)
        return self

    def build(self) -> str:
        """构建最终的提示词"""
        parts = []

        if self.role:
            parts.append(f"角色：{self.role}")

        if self.context:
            parts.append(f"背景：{self.context}")

        if self.task:
            parts.append(f"任务：{self.task}")

        if self.examples:
            parts.append("示例：")
            for i, example in enumerate(self.examples, 1):
                parts.append(f"  输入{i}：{example['input']}")
                parts.append(f"  输出{i}：{example['output']}")

        if self.format:
            parts.append(f"输出格式：{self.format}")

        if self.constraints:
            parts.append("约束条件：")
            for constraint in self.constraints:
                parts.append(f"  - {constraint}")

        return "\n".join(parts)


def simulate_ai_call(prompt: str, api_key: Optional[str] = None) -> Dict:
    """
    模拟 AI API 调用（实际项目中替换为真实 API 调用）
    这里仅演示如何使用结构化提示词
    """
    print("=" * 60)
    print("发送给 AI 的提示词：")
    print("-" * 60)
    print(prompt)
    print("=" * 60)

    # 这里仅做演示，实际项目中会调用真实的 API
    # 例如：OpenAI API、Anthropic API 等

    return {
        "status": "success",
        "prompt_sent": prompt,
        "message": "这是 AI 的模拟回复（实际使用时会替换为真实 API 响应）",
        "tips": "在 runoob 实际项目中，请配置你的 API Key 并调用真实 API"
    }

# ============================================
# 使用示例 1：写邮件
# ============================================

print("\n【示例 1：写邮件】")

prompt1 = (PromptBuilder()
           .set_role("你是一名专业的商务写作助手，擅长英文邮件写作")
           .set_context("我是 runoob 公司的市场经理，需要给客户写一封跟进邮件")
           .set_task("写一封邮件，询问客户对我们产品方案的反馈，并预约下周的会议")
           .set_format("邮件格式，包含：主题、称呼、正文、落款")
           .add_constraint("语气友好但专业")
           .add_constraint("不超过 200 词")
           .build())

result1 = simulate_ai_call(prompt1)
print(f"API 状态：{result1['status']}")


# ============================================
# 使用示例 2：代码优化
# ============================================

print("\n【示例 2：代码优化】")

prompt2 = (PromptBuilder()
           .set_role("你是一位经验丰富的 Python 高级工程师，擅长代码审查")
           .set_task("优化下面的代码，使其更高效、可读性更好")
           .set_context("这是一段处理学生成绩数据的代码，运行速度有点慢")
           .set_format("输出优化后的代码，并用注释说明改动原因")
           .add_constraint("保持原有功能不变")
           .add_constraint("兼容 Python 3.8+")
           .build())

result2 = simulate_ai_call(prompt2)
print(f"API 状态：{result2['status']}")