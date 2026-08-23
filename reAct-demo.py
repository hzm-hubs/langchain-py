from typing import List, Dict,Optional
# 模拟思考执行过程
class ReActAgent:
    """demo"""
    def __init__(self):
        self.steps: List[Dict[str,str]] = [] # 记录步骤
        self.knowledge = {
            "北京": "北京，中国首都，人口约 2189 万",
            "上海": "上海，中国经济中心，人口约 2489 万",
            "深圳": "深圳，中国科技城市，人口约 1768 万",
            "广州": "广州，中国南方城市，人口约 1873 万",
        } # 模拟知识库
    def think(self,thought:str):
        """思考步骤"""
        print(f"self：{self.steps}")
        self.steps.append({
            "type": '思考',
            "content": thought
        })
        print(f"&#x1f914; 思考：{thought}")
    def act(self,action:str,action_input:str):
        """行动步骤"""
        self.steps.append({
            "type": "行动",
            "content": f"{action}:{action_input}"
        })
        print(f"&#x26a1; 行动：{action} → {action_input}")

        #模拟执行动作
        if action == '搜索':
            result = self.knowledge.get(action_input,'未搜索到相关内容')
        elif action == '计算':
            try:
                result = f"计算结果:{eval(action_input)}"
            except:
                result = "计算错误"
        else:
            result = "未知操作"
        return result
    def observe(self,observation:str):
        """观察步骤"""
        self.steps.append({
            "type":"观察",
            "content": observation
        })
        print(f"&#x1f441;&#xfe0f;  观察：{observation}")
    def finish(self,answer:str):
        """完成任务"""
        self.steps.append({
            "type":"完成",
            "content": answer
        })
        print(f"&#x2705; 完成：{answer}")
        return answer
    def get_history(self) -> str:
        """获取轨迹"""
        lines = []
        for step in self.steps:
            lines.append(f"[{step['type']}] {step['content']}")
        return "\n".join(lines)   

def solve_city_problem():
    """用 ReAct 框架解决一个问题：比较两个城市的人口"""

    print("=" * 60)
    print("问题：北京和深圳哪个城市人口更多？")
    print("=" * 60)
    print()

    agent = ReActAgent()

    # 步骤 1：思考需要做什么
    agent.think("要比较北京和深圳的人口，我需要先知道两个城市的人口数据。")

    # 步骤 2：搜索北京的人口
    observation1 = agent.act("搜索", "北京")
    agent.observe(observation1)

    # 步骤 3：搜索深圳的人口
    agent.think("现在我需要搜索深圳的人口数据。")
    observation2 = agent.act("搜索", "深圳")
    agent.observe(observation2)

    # 步骤 4：比较并总结
    agent.think("北京人口约 2189 万，深圳人口约 1768 万。2189 > 1768，所以北京人口更多。")
    agent.finish("北京的人口比深圳多。")

    print()
    print("=" * 60)
    print("完整轨迹：")
    print("-" * 60)
    print(agent.get_history())


# 执行示例
solve_city_problem()